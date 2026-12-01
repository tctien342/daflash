// Independent quantized matvec fixture over the pinned GGML CPU implementation.
//
// For each stored physical dtype used by the pinned UD-IQ4_XS pack, this harness:
//   1. builds a deterministic valid packed row with ggml_quantize_chunk();
//   2. dequantizes that exact row with ggml's own to_float();
//   3. quantizes adversarial f32 activations with the CPU trait's from_float() (the same
//      conversion ggml_mul_mat uses for src1);
//   4. runs the real ggml_mul_mat on the CPU graph and compares its output with
//      dot(dequantized weights, f32 activations) and dot(dequantized weights, dequantized
//      activations).
//
// It reports the source-level vec_dot_type and the actual host's kernel/ISA capabilities, and it
// never claims that the measured activation-quantization error explains the full-model G1 result.
//
// Build/run: see README.md. Exit codes: 0 ok, 2 a control check failed, 3 setup failure.

#include "ggml.h"
#include "ggml-cpu.h"

#include <dlfcn.h>
#include <sys/utsname.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace {

constexpr const char * kTool = "qfn-quant-dot/1";

uint64_t g_rng = 0x123456789abcdef0ULL;

uint64_t splitmix64() {
    uint64_t z = (g_rng += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

float uniform_signed() {
    const double unit = (double) (int64_t) (splitmix64() >> 11) * 0x1.0p-53; // [0,1)
    return (float) (2.0 * unit - 1.0);
}

std::string sha256_hex(const void * data, size_t size);

void sha256_init(uint32_t state[8]);
void sha256_block(uint32_t state[8], const uint8_t block[64]);
std::string sha256_hex(const void * data, size_t size) {
    uint32_t state[8];
    sha256_init(state);
    const uint8_t * bytes = (const uint8_t *) data;
    size_t i = 0;
    for (; i + 64 <= size; i += 64) {
        sha256_block(state, bytes + i);
    }
    uint8_t tail[128] = {0};
    const size_t rem = size - i;
    memcpy(tail, bytes + i, rem);
    tail[rem] = 0x80;
    const size_t tail_len = rem + 1 + 8 <= 64 ? 64 : 128;
    const uint64_t bits = (uint64_t) size * 8;
    for (int b = 0; b < 8; ++b) {
        tail[tail_len - 1 - b] = (uint8_t) (bits >> (8 * b));
    }
    sha256_block(state, tail);
    if (tail_len == 128) {
        sha256_block(state, tail + 64);
    }
    char out[65];
    for (int w = 0; w < 8; ++w) {
        std::snprintf(out + w * 8, 9, "%08x", state[w]);
    }
    return std::string(out, 64);
}

constexpr uint32_t kK[64] = {
    0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
    0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
    0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
    0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
    0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
    0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
    0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
    0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2};

inline uint32_t rotr(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }

void sha256_init(uint32_t s[8]) {
    const uint32_t init[8] = {0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,
                              0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19};
    memcpy(s, init, sizeof(init));
}

void sha256_block(uint32_t s[8], const uint8_t block[64]) {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
        w[i] = ((uint32_t) block[i*4] << 24) | ((uint32_t) block[i*4+1] << 16) |
               ((uint32_t) block[i*4+2] << 8) | (uint32_t) block[i*4+3];
    }
    for (int i = 16; i < 64; ++i) {
        const uint32_t s0 = rotr(w[i-15], 7) ^ rotr(w[i-15], 18) ^ (w[i-15] >> 3);
        const uint32_t s1 = rotr(w[i-2], 17) ^ rotr(w[i-2], 19) ^ (w[i-2] >> 10);
        w[i] = w[i-16] + s0 + w[i-7] + s1;
    }
    uint32_t a=s[0], b=s[1], c=s[2], d=s[3], e=s[4], f=s[5], g=s[6], h=s[7];
    for (int i = 0; i < 64; ++i) {
        const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
        const uint32_t ch = (e & f) ^ (~e & g);
        const uint32_t t1 = h + S1 + ch + kK[i] + w[i];
        const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
        const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        const uint32_t t2 = S0 + maj;
        h=g; g=f; f=e; e=d+t1; d=c; c=b; b=a; a=t1+t2;
    }
    s[0]+=a; s[1]+=b; s[2]+=c; s[3]+=d; s[4]+=e; s[5]+=f; s[6]+=g; s[7]+=h;
}

std::string symbol_of(const void * fn) {
    Dl_info info;
    if (fn != nullptr && dladdr(fn, &info) != 0 && info.dli_sname != nullptr) {
        return info.dli_sname;
    }
    return "<unresolved>";
}

struct CaseResult {
    std::string name;
    double upstream = 0.0;
    double dot_f32_f64 = 0.0;
    double dot_f32_f32acc = 0.0;
    double dot_deq_f64 = 0.0;
    double act_max_err = 0.0;
    bool weight_finite = true;
    bool act_finite = true;
    std::string act_sha256;
    std::string act_q_sha256;
    std::vector<float> act;
    std::vector<uint8_t> act_q;
};

struct TypeResult {
    std::string name;
    int type_id = 0;
    int64_t blck = 0;
    size_t type_size = 0;
    int64_t n = 0;
    std::string vec_dot_type;
    int64_t vd_blck = 0;
    size_t vd_type_size = 0;
    std::string from_float_symbol;
    std::string vec_dot_symbol;
    double weight_rel_l2 = 0.0;
    std::string weight_f32_sha256;
    std::string weight_packed_sha256;
    std::vector<uint8_t> packed;
    std::vector<CaseResult> cases;
};

double dot_f64(const std::vector<float> & a, const std::vector<float> & b) {
    double sum = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        sum += (double) a[i] * (double) b[i];
    }
    return sum;
}

float dot_f32acc(const std::vector<float> & a, const std::vector<float> & b) {
    float sum = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

// The actual ggml_mul_mat call: src0 packed [n,1], src1 f32 [n,1].
double run_upstream(enum ggml_type type, const std::vector<uint8_t> & packed,
                    const std::vector<float> & act, int64_t n, bool * ok) {
    struct ggml_init_params params = { 32u * 1024u * 1024u, nullptr, false };
    struct ggml_context * ctx = ggml_init(params);
    if (ctx == nullptr) {
        *ok = false;
        return 0.0;
    }
    struct ggml_tensor * w = ggml_new_tensor_2d(ctx, type, n, 1);
    struct ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, 1);
    struct ggml_tensor * y = ggml_mul_mat(ctx, w, x);
    struct ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, y);
    memcpy(w->data, packed.data(), packed.size());
    memcpy(x->data, act.data(), act.size() * sizeof(float));
    const enum ggml_status status = ggml_graph_compute_with_ctx(ctx, graph, 1);
    double result = 0.0;
    if (status == GGML_STATUS_SUCCESS) {
        float value = 0.0f;
        memcpy(&value, y->data, sizeof(value));
        result = value;
        *ok = true;
    } else {
        *ok = false;
    }
    ggml_free(ctx);
    return result;
}

// Mirrors the pinned block_q8_K layout (ggml-common.h). Q8_K is a dot-only intermediate type
// without a public to_float trait, so its dequantization is expressed here from the documented
// block structure: float d, int8 qs[QK_K], int16 bsums[QK_K/16].
struct block_q8_K_mirror {
    float d;
    int8_t qs[256];
    int16_t bsums[16];
};

void dequant_vec_dot_type(enum ggml_type vd_type, const uint8_t * data, float * out, int64_t n) {
    if (vd_type == GGML_TYPE_F32) {
        memcpy(out, data, (size_t) n * sizeof(float));
        return;
    }
    if (vd_type == GGML_TYPE_Q8_K) {
        const block_q8_K_mirror * blocks = (const block_q8_K_mirror *) data;
        for (int64_t b = 0; b < n / 256; ++b) {
            for (int64_t i = 0; i < 256; ++i) {
                out[b * 256 + i] = blocks[b].d * (float) blocks[b].qs[i];
            }
        }
        return;
    }
    const struct ggml_type_traits * traits = ggml_get_type_traits(vd_type);
    if (traits->to_float == nullptr) {
        std::fprintf(stderr, "no to_float for vec_dot_type %s\n", traits->type_name);
        std::exit(3);
    }
    traits->to_float(data, out, n);
}

std::vector<float> activation(const std::string & name, int64_t n, int64_t vd_blck) {
    std::vector<float> x((size_t) n);
    if (name == "dyadic_grid") {
        for (int64_t b = 0; b < n / vd_blck; ++b) {
            for (int64_t i = 0; i < vd_blck; ++i) {
                const int64_t idx = b * vd_blck + i;
                int64_t k;
                if (i == 0) {
                    k = 127;
                } else if (i == 1) {
                    k = -127;
                } else if (i == 2) {
                    k = 0;
                } else {
                    k = ((idx * 37 + b * 11) % 255) - 127;
                }
                x[(size_t) idx] = (float) k / 128.0f;
            }
        }
    } else if (name == "q8_ties") {
        for (int64_t b = 0; b < n / vd_blck; ++b) {
            for (int64_t i = 0; i < vd_blck; ++i) {
                const int64_t idx = b * vd_blck + i;
                if (i == 0) {
                    x[(size_t) idx] = 127.0f / 128.0f;
                } else {
                    const int64_t k = ((idx * 29 + b * 7) % 253) - 126;
                    x[(size_t) idx] = ((float) k + 0.5f) / 128.0f;
                }
            }
        }
    } else if (name == "zero_scale") {
        std::fill(x.begin(), x.end(), 0.0f);
    } else if (name == "signed_extremes") {
        const float pattern[8] = {4.0f, -4.0f, 0.0f, 1e-3f, -1e-3f, 3.999f, -3.999f, 2.0f};
        for (int64_t i = 0; i < n; ++i) {
            x[(size_t) i] = pattern[i % 8];
        }
    } else if (name == "random") {
        for (int64_t i = 0; i < n; ++i) {
            x[(size_t) i] = uniform_signed();
        }
    } else {
        std::fill(x.begin(), x.end(), 0.0f);
    }
    return x;
}

std::string host_os() {
    struct utsname u;
    if (uname(&u) != 0) {
        return "<unknown>";
    }
    return std::string(u.sysname) + " " + u.release + " " + u.machine;
}

std::string caps() {
    char buf[512];
    std::snprintf(buf, sizeof(buf),
        "neon=%d dotprod=%d matmul_int8=%d sve=%d sme=%d avx2=%d avx512=%d fma=%d f16c=%d",
        ggml_cpu_has_neon(), ggml_cpu_has_dotprod(), ggml_cpu_has_matmul_int8(),
        ggml_cpu_has_sve(), ggml_cpu_has_sme(), ggml_cpu_has_avx2(),
        ggml_cpu_has_avx512(), ggml_cpu_has_fma(), ggml_cpu_has_f16c());
    return buf;
}

} // namespace


#ifndef QFN_COMMIT
#define QFN_COMMIT ""
#endif
#ifndef QFN_QWEN4EXP_SHA
#define QFN_QWEN4EXP_SHA ""
#endif
#ifndef QFN_GGML_CPU_SHA
#define QFN_GGML_CPU_SHA ""
#endif

constexpr const char * kPinQwen4exp = "5f51da1271186b4f1fe2480efc5b5ebc2d13b51786123debc57bf8d17e6745ab";
constexpr const char * kPinGgmlCpu   = "1633dd82913523668f3ff5db7880d630d56944e20f6c2a41a7b4fe90673eb6cf";
constexpr const char * kVectorFormat = "qfn-quant-dot-vectors/1";

void appendf(std::string & out, const char * fmt, ...) {
    char buffer[1024];
    va_list args;
    va_start(args, fmt);
    const int n = std::vsnprintf(buffer, sizeof(buffer), fmt, args);
    va_end(args);
    if (n > 0) {
        out.append(buffer, std::min((size_t) n, sizeof(buffer) - 1));
    }
}

bool write_all(const char * path, const void * data, size_t size) {
    std::FILE * file = std::fopen(path, "wb");
    if (file == nullptr) {
        return false;
    }
    bool ok = std::fwrite(data, 1, size, file) == size;
    if (std::fclose(file) != 0) {
        ok = false;
    }
    return ok;
}

// Writes vectors.bin + manifest.json into a directory that must not exist yet.
bool export_bundle(const char * dir, const std::vector<TypeResult> & results, std::string & out_summary) {
    if (mkdir(dir, 0700) != 0) {
        std::fprintf(stderr, "export: cannot create %s: %s\n", dir, std::strerror(errno));
        return false;
    }

    std::vector<uint8_t> blob;
    std::string manifest;
    size_t vectors = 0;

    appendf(manifest, "{\n  \"format\": \"%s\",\n", kVectorFormat);
    appendf(manifest, "  \"tool\": \"%s\",\n", kTool);
    appendf(manifest, "  \"pin\": {\"commit\": \"%s\", \"qwen4exp_sha256\": \"%s\", \"ggml_cpu_sha256\": \"%s\"},\n",
            QFN_COMMIT, QFN_QWEN4EXP_SHA, QFN_GGML_CPU_SHA);
    appendf(manifest, "  \"host\": {\"os\": \"%s\", \"caps\": \"%s\"},\n", host_os().c_str(), caps().c_str());
    appendf(manifest,
        "  \"layout\": {\n"
        "    \"vectors_bin\": \"concatenated slices; offsets and lengths are bytes\",\n"
        "    \"weights\": \"one stored-dtype packed row\",\n"
        "    \"act\": \"f32 little-endian, n values\",\n"
        "    \"act_q\": \"vec_dot_type quantization, little-endian\",\n"
        "    \"expected_upstream\": \"f32 ggml_mul_mat output\",\n"
        "    \"expected_dot_f32_f64\": \"sum(dequantized_weight * original f32 act) in f64\",\n"
        "    \"expected_dot_f32_f32acc\": \"same in f32 accumulation\",\n"
        "    \"expected_dot_deq_f64\": \"sum(dequantized_weight * dequantized act) in f64\"\n"
        "  },\n");
    appendf(manifest, "  \"types\": [\n");

    for (size_t t = 0; t < results.size(); ++t) {
        const TypeResult & tr = results[t];
        appendf(manifest,
            "    {\"type\": \"%s\", \"vec_dot_type\": \"%s\", \"from_float\": \"%s\", \"vec_dot\": \"%s\", "
            "\"blck\": %lld, \"type_size\": %zu, \"n\": %lld, "
            "\"vec_dot_blck\": %lld, \"vec_dot_type_size\": %zu, "
            "\"weight_f32_sha256\": \"%s\", \"weight_packed_sha256\": \"%s\", \"cases\": [\n",
            tr.name.c_str(), tr.vec_dot_type.c_str(), tr.from_float_symbol.c_str(), tr.vec_dot_symbol.c_str(),
            (long long) tr.blck, tr.type_size, (long long) tr.n,
            (long long) tr.vd_blck, tr.vd_type_size,
            tr.weight_f32_sha256.c_str(), tr.weight_packed_sha256.c_str());
        for (size_t c = 0; c < tr.cases.size(); ++c) {
            const CaseResult & cr = tr.cases[c];
            const size_t weights_offset = blob.size();
            blob.insert(blob.end(), tr.packed.begin(), tr.packed.end());
            const size_t act_offset = blob.size();
            const uint8_t * act_bytes = (const uint8_t *) cr.act.data();
            blob.insert(blob.end(), act_bytes, act_bytes + cr.act.size() * sizeof(float));
            const size_t act_q_offset = blob.size();
            blob.insert(blob.end(), cr.act_q.begin(), cr.act_q.end());
            ++vectors;
            appendf(manifest,
                "      {\"case\": \"%s\", "
                "\"weights\": {\"offset\": %zu, \"len\": %zu, \"sha256\": \"%s\"}, "
                "\"act\": {\"offset\": %zu, \"len\": %zu, \"sha256\": \"%s\"}, "
                "\"act_q\": {\"offset\": %zu, \"len\": %zu, \"sha256\": \"%s\"}, "
                "\"expected_upstream\": %.17g, \"expected_dot_f32_f64\": %.17g, "
                "\"expected_dot_f32_f32acc\": %.17g, \"expected_dot_deq_f64\": %.17g, "
                "\"act_max_err\": %.9g, \"zero_scale\": %s}%s\n",
                cr.name.c_str(),
                weights_offset, tr.packed.size(), tr.weight_packed_sha256.c_str(),
                act_offset, cr.act.size() * sizeof(float), cr.act_sha256.c_str(),
                act_q_offset, cr.act_q.size(), cr.act_q_sha256.c_str(),
                cr.upstream, cr.dot_f32_f64, cr.dot_f32_f32acc, cr.dot_deq_f64, cr.act_max_err,
                cr.name == "zero_scale" ? "true" : "false",
                c + 1 == tr.cases.size() ? "" : ",");
        }
        appendf(manifest, "    ]}%s\n", t + 1 == results.size() ? "" : ",");
    }
    appendf(manifest, "  ],\n");

    // Witness for the converter difference: the same vec_dot_type does not imply a byte-identical
    // converter. Q8_0 NEON computes 1/(max/127); the Broadwell path computes 127/max. This is f32
    // arithmetic only (not an x86 measurement) and is explicitly outside the counted vectors.
    std::string witness = "  \"witnesses\": {\"kind\": \"q8_0_scale_reciprocal\", "
        "\"note\": \"same vec_dot_type, different converter rounding; f32 arithmetic witness, not an x86 run\", "
        "\"items\": [";
    int witness_count = 0;
    auto add_witness = [&](float max_value) {
        if (!(max_value > 0.0f) || !std::isfinite(max_value)) {
            return;
        }
        const float d = max_value / 127.0f;
        const float neon_id = 1.0f / d;
        const float broadwell_id = 127.0f / max_value;
        if (neon_id == broadwell_id) {
            return;
        }
        // Look for a tie value that actually rounds to different bytes under the two formulas.
        float x = max_value * 0.5f;
        int q_neon = (int) std::lroundf(x * neon_id);
        int q_broadwell = (int) std::lroundf(x * broadwell_id);
        int tie_k = -1;
        for (int k = 0; k < 127; ++k) {
            const float candidate = d * ((float) k + 0.5f);
            const int a = (int) std::lroundf(candidate * neon_id);
            const int b = (int) std::lroundf(candidate * broadwell_id);
            if (a != b) {
                x = candidate;
                q_neon = a;
                q_broadwell = b;
                tie_k = k;
                break;
            }
        }
        uint32_t mb, nb, bb;
        memcpy(&mb, &max_value, 4);
        memcpy(&nb, &neon_id, 4);
        memcpy(&bb, &broadwell_id, 4);
        appendf(witness,
            "%s{\"max\": %.9g, \"max_bits\": \"%08x\", \"neon_id\": %.9g, \"neon_id_bits\": \"%08x\", "
            "\"broadwell_id\": %.9g, \"broadwell_id_bits\": \"%08x\", \"tie_k\": %d, \"sample_x\": %.9g, "
            "\"q_neon\": %d, \"q_broadwell\": %d}",
            witness_count == 0 ? "" : ", ", max_value, mb, neon_id, nb, broadwell_id, bb, tie_k, x,
            q_neon, q_broadwell);
        ++witness_count;
    };
    for (float max_value = 1.0f; max_value < 2.0f && witness_count < 8; max_value = std::nextafterf(max_value, 2.0f)) {
        add_witness(max_value);
    }
    for (float max_value = 4.0f; max_value < 4.5f && witness_count < 8; max_value = std::nextafterf(max_value, 4.5f)) {
        add_witness(max_value);
    }
    const float fixed_maxima[] = {3.999f, 0.9921875f, 0.1f, 0.3f, 1.234567f, 7.0f};
    for (float max_value : fixed_maxima) {
        if (witness_count >= 8) {
            break;
        }
        add_witness(max_value);
    }
    appendf(witness, "]},\n");
    manifest += witness;
    appendf(manifest, "  \"counts\": {\"types\": %zu, \"vectors\": %zu, \"witnesses\": %d},\n",
            results.size(), vectors, witness_count);
    appendf(manifest, "  \"vectors\": {\"path\": \"vectors.bin\", \"bytes\": %zu, \"sha256\": \"%s\"}\n}\n",
            blob.size(), sha256_hex(blob.data(), blob.size()).c_str());

    const std::string manifest_text = manifest;
    const std::string manifest_sha = sha256_hex(manifest_text.data(), manifest_text.size());
    const std::string vectors_sha = sha256_hex(blob.data(), blob.size());

    std::string vectors_path = std::string(dir) + "/vectors.bin";
    std::string manifest_path = std::string(dir) + "/manifest.json";
    if (!write_all(vectors_path.c_str(), blob.data(), blob.size())) {
        std::fprintf(stderr, "export: failed writing %s\n", vectors_path.c_str());
        std::remove(vectors_path.c_str());
        rmdir(dir);
        return false;
    }
    if (!write_all(manifest_path.c_str(), manifest_text.data(), manifest_text.size())) {
        std::fprintf(stderr, "export: failed writing %s\n", manifest_path.c_str());
        std::remove(manifest_path.c_str());
        std::remove(vectors_path.c_str());
        rmdir(dir);
        return false;
    }

    out_summary = "export_dir=" + std::string(dir) +
                  "\nvectors=" + std::to_string(vectors) +
                  "\ntypes=" + std::to_string(results.size()) +
                  "\nvectors_bin_sha256=" + vectors_sha +
                  "\nmanifest_sha256=" + manifest_sha;
    return true;
}

int main(int argc, char ** argv) {
    const char * out_path = nullptr;
    const char * export_dir = nullptr;
    const char * expect_commit = nullptr;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--out") == 0 && i + 1 < argc) {
            out_path = argv[++i];
        } else if (std::strcmp(argv[i], "--export") == 0 && i + 1 < argc) {
            export_dir = argv[++i];
        } else if (std::strcmp(argv[i], "--expect-commit") == 0 && i + 1 < argc) {
            expect_commit = argv[++i];
        } else if (std::strcmp(argv[i], "--help") == 0) {
            std::printf("usage: %s [--out results.json] [--export DIR --expect-commit SHA]\n", argv[0]);
            return 0;
        } else {
            std::fprintf(stderr, "unknown argument %s\n", argv[i]);
            return 3;
        }
    }

    if (std::string(QFN_QWEN4EXP_SHA) != kPinQwen4exp ||
        std::string(QFN_GGML_CPU_SHA) != kPinGgmlCpu) {
        std::fprintf(stderr, "pin check failed: qwen4exp=%s ggml_cpu=%s\n", QFN_QWEN4EXP_SHA, QFN_GGML_CPU_SHA);
        return 3;
    }
    if (expect_commit != nullptr) {
        if (std::string(QFN_COMMIT).empty() || std::string(QFN_COMMIT) != expect_commit) {
            std::fprintf(stderr, "pin check failed: built commit '%s', expected '%s'\n", QFN_COMMIT, expect_commit);
            return 3;
        }
    }
    if (export_dir != nullptr && expect_commit == nullptr) {
        std::fprintf(stderr, "--export requires --expect-commit so the bundle records a checked pin\n");
        return 3;
    }

    ggml_cpu_init();

    const enum ggml_type types[] = {
        GGML_TYPE_F32, GGML_TYPE_BF16, GGML_TYPE_Q8_0, GGML_TYPE_Q6_K, GGML_TYPE_Q5_0,
        GGML_TYPE_Q2_0, GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ4_XS, GGML_TYPE_IQ4_NL,
    };
    const char * cases[] = {"dyadic_grid", "q8_ties", "zero_scale", "signed_extremes", "random"};

    std::vector<TypeResult> results;
    bool controls_ok = true;

    for (enum ggml_type type : types) {
        const struct ggml_type_traits * traits = ggml_get_type_traits(type);
        const struct ggml_type_traits_cpu * cpu = ggml_get_type_traits_cpu(type);
        if (traits == nullptr || cpu == nullptr || cpu->vec_dot_type == GGML_TYPE_COUNT) {
            std::fprintf(stderr, "no traits for type %d\n", (int) type);
            return 3;
        }
        const int64_t blck = ggml_blck_size(type);
        const int64_t vd_blck = ggml_blck_size(cpu->vec_dot_type);
        const int64_t lcm = blck > vd_blck ? blck : vd_blck;
        int64_t n = lcm == 1 ? 96 : 3 * lcm;
        if (n % blck != 0 || n % vd_blck != 0) {
            std::fprintf(stderr, "bad n for type %s\n", traits->type_name);
            return 3;
        }

        TypeResult tr;
        tr.name = traits->type_name;
        tr.type_id = (int) type;
        tr.blck = blck;
        tr.type_size = ggml_type_size(type);
        tr.n = n;
        tr.vec_dot_type = ggml_get_type_traits(cpu->vec_dot_type)->type_name;
        tr.vd_blck = vd_blck;
        tr.vd_type_size = ggml_type_size(cpu->vec_dot_type);
        const struct ggml_type_traits_cpu * vd_cpu = ggml_get_type_traits_cpu(cpu->vec_dot_type);
        tr.from_float_symbol = symbol_of((const void *) vd_cpu->from_float);
        tr.vec_dot_symbol = symbol_of((const void *) cpu->vec_dot);

        std::vector<float> w((size_t) n);
        for (int64_t i = 0; i < n; ++i) {
            w[(size_t) i] = uniform_signed();
        }
        tr.weight_f32_sha256 = sha256_hex(w.data(), w.size() * sizeof(float));

        const size_t row_size = ggml_row_size(type, n);
        std::vector<uint8_t> packed(row_size);
        const bool needs_imatrix = ggml_quantize_requires_imatrix(type);
        std::vector<float> imatrix((size_t) n, 1.0f);
        const size_t written = ggml_quantize_chunk(type, w.data(), packed.data(), 0, 1, n,
                                                   needs_imatrix ? imatrix.data() : nullptr);
        if (written != row_size) {
            std::fprintf(stderr, "quantize failed for %s: %zu != %zu\n", traits->type_name, written, row_size);
            return 3;
        }
        tr.weight_packed_sha256 = sha256_hex(packed.data(), packed.size());
        tr.packed = packed;

        std::vector<float> w_deq((size_t) n);
        if (traits->to_float != nullptr) {
            traits->to_float(packed.data(), w_deq.data(), n);
        } else if (type == GGML_TYPE_F32) {
            memcpy(w_deq.data(), packed.data(), (size_t) n * sizeof(float));
        } else {
            std::fprintf(stderr, "no to_float for %s\n", traits->type_name);
            return 3;
        }
        const double wnorm = std::sqrt(dot_f64(w, w));
        const double wdiff = std::sqrt(dot_f64(w_deq, w_deq) - 2.0 * dot_f64(w, w_deq) + dot_f64(w, w));
        tr.weight_rel_l2 = wnorm > 0.0 ? wdiff / wnorm : 0.0;

        for (const char * case_name : cases) {
            std::vector<float> act = activation(case_name, n, vd_blck);
            CaseResult cr;
            cr.name = case_name;
            cr.act_sha256 = sha256_hex(act.data(), act.size() * sizeof(float));

            std::vector<uint8_t> act_q((size_t) ggml_row_size(cpu->vec_dot_type, n));
            if (vd_cpu->from_float == nullptr) {
                std::fprintf(stderr, "no from_float for vec_dot_type %s of %s\n",
                             tr.vec_dot_type.c_str(), traits->type_name);
                return 3;
            }
            vd_cpu->from_float(act.data(), act_q.data(), n);
            cr.act_q_sha256 = sha256_hex(act_q.data(), act_q.size());

            std::vector<float> act_deq((size_t) n);
            dequant_vec_dot_type(cpu->vec_dot_type, act_q.data(), act_deq.data(), n);

            cr.act_max_err = 0.0;
            for (int64_t i = 0; i < n; ++i) {
                cr.act_max_err = std::max(cr.act_max_err, (double) std::fabs(act_deq[(size_t) i] - act[(size_t) i]));
            }
            cr.weight_finite = std::all_of(w_deq.begin(), w_deq.end(), [](float v) { return std::isfinite(v); });
            cr.act_finite = std::all_of(act_deq.begin(), act_deq.end(), [](float v) { return std::isfinite(v); });

            cr.dot_f32_f64 = dot_f64(w_deq, act);
            cr.dot_f32_f32acc = (double) dot_f32acc(w_deq, act);
            cr.dot_deq_f64 = dot_f64(w_deq, act_deq);

            bool ok = false;
            cr.upstream = run_upstream(type, packed, act, n, &ok);
            if (!ok) {
                std::fprintf(stderr, "mul_mat failed for %s/%s\n", traits->type_name, case_name);
                return 3;
            }
            cr.act = act;
            cr.act_q = act_q;

            const double scale = std::max(1.0, std::fabs(cr.dot_f32_f64));
            if (type == GGML_TYPE_F32) {
                if (std::fabs(cr.upstream - cr.dot_f32_f64) > 1e-5 * scale) {
                    std::fprintf(stderr, "F32 control failed at %s: %.9g vs %.9g\n",
                                 case_name, cr.upstream, cr.dot_f32_f64);
                    controls_ok = false;
                }
            }
            if (std::strcmp(case_name, "dyadic_grid") == 0) {
                if (cr.act_max_err > 0.0) {
                    std::fprintf(stderr, "exact-activation control failed for %s: max err %.3g\n",
                                 traits->type_name, cr.act_max_err);
                    controls_ok = false;
                }
                if (std::fabs(cr.upstream - cr.dot_deq_f64) > 1e-3 * scale) {
                    std::fprintf(stderr, "dyadic upstream/dequant mismatch for %s: %.9g vs %.9g\n",
                                 traits->type_name, cr.upstream, cr.dot_deq_f64);
                    controls_ok = false;
                }
            }
            if (std::strcmp(case_name, "zero_scale") == 0) {
                if (cr.upstream != 0.0 || cr.dot_f32_f64 != 0.0 || cr.dot_deq_f64 != 0.0 ||
                    cr.act_max_err != 0.0) {
                    std::fprintf(stderr, "zero-scale control failed for %s: up=%.9g f32=%.9g deq=%.9g act=%.3g\n",
                                 traits->type_name, cr.upstream, cr.dot_f32_f64, cr.dot_deq_f64, cr.act_max_err);
                    controls_ok = false;
                }
            }
            tr.cases.push_back(cr);
        }
        results.push_back(tr);
    }

    // No non-finite value may reach the JSON or a bundle.
    for (const TypeResult & tr : results) {
        for (const CaseResult & cr : tr.cases) {
            if (!std::isfinite(cr.upstream) || !std::isfinite(cr.dot_f32_f64) ||
                !std::isfinite(cr.dot_f32_f32acc) || !std::isfinite(cr.dot_deq_f64) ||
                !std::isfinite(cr.act_max_err) || !cr.weight_finite || !cr.act_finite) {
                std::fprintf(stderr, "non-finite value in %s/%s; refusing to write output\n",
                             tr.name.c_str(), cr.name.c_str());
                return 3;
            }
        }
    }

    if (out_path != nullptr) {
        std::FILE * out = std::fopen(out_path, "wb");
        if (out == nullptr) {
            std::fprintf(stderr, "cannot open %s\n", out_path);
            return 3;
        }
        std::fprintf(out, "{\n  \"tool\": \"%s\",\n", kTool);
        std::fprintf(out, "  \"llama_commit\": \"%s\",\n", QFN_COMMIT[0] ? QFN_COMMIT : "918fe468dbaae80bcdaf975c1b368023f2578ead");
        std::fprintf(out, "  \"host_os\": \"%s\",\n", host_os().c_str());
        std::fprintf(out, "  \"host_caps\": \"%s\",\n", caps().c_str());
        std::fprintf(out, "  \"types\": [\n");
        for (size_t t = 0; t < results.size(); ++t) {
            const TypeResult & tr = results[t];
            std::fprintf(out, "    {\"type\": \"%s\", \"type_id\": %d, \"blck\": %lld, \"type_size\": %zu, \"n\": %lld,\n",
                         tr.name.c_str(), tr.type_id, (long long) tr.blck, tr.type_size, (long long) tr.n);
            std::fprintf(out, "     \"vec_dot_type\": \"%s\", \"from_float\": \"%s\", \"vec_dot\": \"%s\",\n",
                         tr.vec_dot_type.c_str(), tr.from_float_symbol.c_str(), tr.vec_dot_symbol.c_str());
            std::fprintf(out, "     \"weight_rel_l2\": %.9g, \"weight_f32_sha256\": \"%s\", \"weight_packed_sha256\": \"%s\",\n",
                         tr.weight_rel_l2, tr.weight_f32_sha256.c_str(), tr.weight_packed_sha256.c_str());
            std::fprintf(out, "     \"cases\": [\n");
            for (size_t c = 0; c < tr.cases.size(); ++c) {
                const CaseResult & cr = tr.cases[c];
                std::fprintf(out,
                    "      {\"case\": \"%s\", \"upstream\": %.9g, \"dot_f32_f64\": %.17g, \"dot_f32_f32acc\": %.17g, "
                    "\"dot_deq_f64\": %.17g, \"err_upstream_vs_f32\": %.9g, \"err_upstream_vs_deq\": %.9g, "
                    "\"err_deq_vs_f32\": %.9g, \"act_max_err\": %.9g, \"act_sha256\": \"%s\", \"act_q_sha256\": \"%s\", "
                    "\"weight_finite\": %s, \"act_finite\": %s}%s\n",
                    cr.name.c_str(), cr.upstream, cr.dot_f32_f64, cr.dot_f32_f32acc, cr.dot_deq_f64,
                    std::fabs(cr.upstream - cr.dot_f32_f64),
                    std::fabs(cr.upstream - cr.dot_deq_f64),
                    std::fabs(cr.dot_deq_f64 - cr.dot_f32_f64),
                    cr.act_max_err, cr.act_sha256.c_str(), cr.act_q_sha256.c_str(),
                    cr.weight_finite ? "true" : "false", cr.act_finite ? "true" : "false",
                    c + 1 == tr.cases.size() ? "" : ",");
            }
            std::fprintf(out, "     ]}%s\n", t + 1 == results.size() ? "" : ",");
        }
        std::fprintf(out, "  ],\n  \"controls_ok\": %s\n}\n", controls_ok ? "true" : "false");
        if (std::ferror(out) || std::fclose(out) != 0) {
            std::fprintf(stderr, "write error on %s\n", out_path);
            return 3;
        }
    }

    std::printf("type            vd_type  n     case             upstream     |up-f32|     |up-deq|    |deq-f32|   act_err\n");
    for (const TypeResult & tr : results) {
        for (const CaseResult & cr : tr.cases) {
            std::printf("%-15s %-8s %-5lld %-16s %11.5f %12.3e %12.3e %12.3e %10.3e\n",
                        tr.name.c_str(), tr.vec_dot_type.c_str(), (long long) tr.n, cr.name.c_str(),
                        cr.upstream, std::fabs(cr.upstream - cr.dot_f32_f64),
                        std::fabs(cr.upstream - cr.dot_deq_f64),
                        std::fabs(cr.dot_deq_f64 - cr.dot_f32_f64), cr.act_max_err);
        }
    }
    std::printf("controls_ok=%s\n", controls_ok ? "true" : "false");

    if (export_dir != nullptr) {
        if (!controls_ok) {
            std::fprintf(stderr, "refusing to export: controls failed\n");
            return 2;
        }
        std::string summary;
        if (!export_bundle(export_dir, results, summary)) {
            return 3;
        }
        std::printf("%s\n", summary.c_str());
    }
    if (out_path != nullptr) {
        std::printf("results=%s\n", out_path);
    }
    if (std::fflush(stdout) != 0 || std::ferror(stdout)) {
        std::fprintf(stderr, "stdout write error\n");
        return 3;
    }
    return controls_ok ? 0 : 2;
}
