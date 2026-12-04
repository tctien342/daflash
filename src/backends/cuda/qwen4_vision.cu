// src/backends/cuda/qwen4_vision.cu - one-card Qwen4 mmproj-F16 vision encoder.
//
// The graph is the pinned `tools/mtmd/models/qwen3vl.cpp` tower with the pinned
// mtmd flash-attention path switched off: every operand stays f32 and attention
// is materialized in a bounded query tile. F16 matrices stay resident in their
// stored width and are widened exactly into one f32 scratch immediately before
// the product that reads them; cuBLAS then runs plain FP32 SGEMM (no TF32, no
// BF16), which is the configured ggml FP32 fallback `ggml_vec_dot_f16_f32`: F16
// device operands widened exactly, f32 products, f32 accumulation.
//
// Derived from Basalt (Strata) revision 84710728, `src/vision/encoder_cuda.cu`
// and `src/vision/vision_kernels.cu`. Basalt's private arena, video group tap,
// BF16 weight image and fused fp16 flash-attention kernel are not carried over;
// the still-image graph, the kernel shapes and the launcher split are. See
// LICENSE.basalt and NOTICE in src/vision for the notice and that revision.
//
// Built independently of Cargo, as one command on the NVIDIA guest:
//
//   nvcc --shared -Xcompiler -fPIC -O3 --gpu-architecture=sm_120 -o qwen4_vision.so src/backends/cuda/qwen4_vision.cu -lcublas
//
// The narrow C ABI is src/vision/device.rs, which loads this image with dlopen.
// Nothing here is linked into the Rust binary.

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

constexpr int E = 1152;    // embedding width
constexpr int FF = 4304;   // FFN width
constexpr int NH = 16;     // attention heads
constexpr int DH = 72;     // head width
constexpr int PATCH = 16;  // patch side in pixels
constexpr int MERGE = 2;   // spatial merge side
constexpr int COLUMNS = PATCH * PATCH * 3;
constexpr int MERGER_IN = E * MERGE * MERGE;
constexpr int LAYERS = 27;
constexpr float EPS = 1e-6f;
constexpr int BQ = 512;  // query rows of one attention tile
constexpr int ABI = 1;
constexpr size_t ALIGN = 256;

constexpr float GELU_SQRT_2_OVER_PI = 0.7978846f;
constexpr float GELU_COEFFICIENT = 0.044715f;

size_t up(size_t bytes) { return (bytes + ALIGN - 1) / ALIGN * ALIGN; }

void set_error(char* err, int capacity, const char* format, ...) {
    if (!err || capacity <= 0) return;
    va_list args;
    va_start(args, format);
    std::vsnprintf(err, static_cast<size_t>(capacity), format, args);
    va_end(args);
}

// `ggml_rope_multi` with GGML_ROPE_TYPE_VISION and four equal sections rotates
// the channel pairs by the patch row and then by the patch column, with the
// frequency step of its `n_dims = DH/2` rotated width.
__device__ float rope_step() {
    __shared__ float step;
    if (threadIdx.x == 0) step = powf(10000.0f, -2.0f / static_cast<float>(DH / 2));
    __syncthreads();
    return step;
}

// Merge-order token to patch column and row: the x parity is the fastest index,
// then the y parity, then the merged column and row.
__device__ __forceinline__ void merge_token(int token, int px, int& x, int& y) {
    const int half_width = px / 2;
    x = 2 * ((token / 4) % half_width) + (token & 1);
    y = 2 * (token / (2 * px)) + ((token >> 1) & 1);
}

// The tanh GELU of the pinned CUDA unary kernel (`ggml_cuda_op_gelu_single`):
// f32 in, f32 out, no narrowing and no clamps. The CPU reference's F16 table
// path is what `src/vision/graph.rs` reproduces; the device path follows the
// CUDA kernel the reference device run uses.
__device__ __forceinline__ float gelu(float value) {
    return 0.5f * value * (1.0f + tanhf(GELU_SQRT_2_OVER_PI * value * (1.0f + GELU_COEFFICIENT * value * value)));
}

__device__ __forceinline__ float block_sum(float value, float* scratch) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    __syncthreads();  // no warp may write scratch before every reader of the last result has it
    for (int offset = 16; offset > 0; offset >>= 1) value += __shfl_down_sync(0xffffffffu, value, offset);
    if (lane == 0) scratch[warp] = value;
    __syncthreads();
    const int warps = (blockDim.x + 31) >> 5;
    value = threadIdx.x < warps ? scratch[threadIdx.x] : 0.0f;
    if (warp == 0) {
        for (int offset = 16; offset > 0; offset >>= 1) value += __shfl_down_sync(0xffffffffu, value, offset);
        if (threadIdx.x == 0) scratch[0] = value;
    }
    __syncthreads();
    return scratch[0];
}

__device__ __forceinline__ float block_max(float value, float* scratch) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    __syncthreads();  // as in block_sum: the buffer is reused across reductions
    for (int offset = 16; offset > 0; offset >>= 1) value = fmaxf(value, __shfl_down_sync(0xffffffffu, value, offset));
    if (lane == 0) scratch[warp] = value;
    __syncthreads();
    const int warps = (blockDim.x + 31) >> 5;
    value = threadIdx.x < warps ? scratch[threadIdx.x] : -INFINITY;
    if (warp == 0) {
        for (int offset = 16; offset > 0; offset >>= 1) value = fmaxf(value, __shfl_down_sync(0xffffffffu, value, offset));
        if (threadIdx.x == 0) scratch[0] = value;
    }
    __syncthreads();
    return scratch[0];
}

// The reference im2col buffer without the mask: one COLUMNS column per patch,
// ordered channel, kernel row, kernel column, narrowed to f16 exactly as the
// reference's F16 im2col buffer is.
__global__ void im2col_k(const float* pixels, float* columns, int width, int height, int px) {
    const int patch = blockIdx.x;
    const int x = patch % px, y = patch / px;
    const size_t plane = static_cast<size_t>(width) * height;
    float* column = columns + static_cast<size_t>(patch) * COLUMNS;
    for (int i = threadIdx.x; i < COLUMNS; i += blockDim.x) {
        const int channel = i / (PATCH * PATCH);
        const int rest = i % (PATCH * PATCH);
        const int row = rest / PATCH, inside = rest % PATCH;
        const size_t source = channel * plane + static_cast<size_t>(y * PATCH + row) * width + x * PATCH + inside;
        column[i] = __half2float(__float2half_rn(pixels[source]));
    }
}

// The 2x2 spatial merge of the reference graph, then the patch bias and the
// caller's bilinearly resized learned positions: one token row per block.
__global__ void embed_k(const float* patches, const float* bias, const float* positions, float* x, int px) {
    const int token = blockIdx.x;
    int tx, ty;
    merge_token(token, px, tx, ty);
    const float* source = patches + static_cast<size_t>(ty * px + tx) * E;
    const float* position = positions + static_cast<size_t>(token) * E;
    float* target = x + static_cast<size_t>(token) * E;
    for (int c = threadIdx.x; c < E; c += blockDim.x) target[c] = source[c] + bias[c] + position[c];
}

// Layer norm over one E-wide row, then the reference weight and bias: the
// two-pass mean and variance of src/vision/graph.rs.
__global__ void layernorm_k(const float* x, const float* weight, const float* bias, float* y) {
    const int row = blockIdx.x;
    const float* source = x + static_cast<size_t>(row) * E;
    float* target = y + static_cast<size_t>(row) * E;
    __shared__ float scratch[32];
    float sum = 0.0f;
    for (int c = threadIdx.x; c < E; c += blockDim.x) sum += source[c];
    const float mean = block_sum(sum, scratch) / E;
    float squares = 0.0f;
    for (int c = threadIdx.x; c < E; c += blockDim.x) {
        const float d = source[c] - mean;
        squares += d * d;
    }
    const float scale = rsqrtf(block_sum(squares, scratch) / E + EPS);
    for (int c = threadIdx.x; c < E; c += blockDim.x) target[c] = (source[c] - mean) * scale * weight[c] + bias[c];
}

// Fused-QKV epilogue: bias, vision M-RoPE on q and k, split into the three
// token-major `[patches][E]` projections the attention tiles read.
__global__ void qkv_epilogue_k(const float* g, const float* bias, float* q, float* k, float* v, int px) {
    const int token = blockIdx.x;
    const float* row = g + static_cast<size_t>(token) * 3 * E;
    float* qr = q + static_cast<size_t>(token) * E;
    float* kr = k + static_cast<size_t>(token) * E;
    float* vr = v + static_cast<size_t>(token) * E;
    int tx, ty;
    merge_token(token, px, tx, ty);
    const float step = rope_step();
    const int half = DH / 2;
    for (int i = threadIdx.x; i < NH * half; i += blockDim.x) {
        const int head = i / half, pair = i % half;
        // Each section restarts at its own position: the row section advances
        // from the row, the column section from the column, so the exponent is
        // the pair index within its section.
        const bool row_section = pair < half / 2;
        float theta = static_cast<float>(row_section ? ty : tx);
        for (int n = pair % (half / 2); n > 0; --n) theta *= step;
        float sine, cosine;
        sincosf(theta, &sine, &cosine);
        const int base = head * DH;
        const float a = row[base + pair] + bias[base + pair];
        const float b = row[base + pair + half] + bias[base + pair + half];
        qr[base + pair] = a * cosine - b * sine;
        qr[base + pair + half] = a * sine + b * cosine;
        const float c = row[E + base + pair] + bias[E + base + pair];
        const float d = row[E + base + pair + half] + bias[E + base + pair + half];
        kr[base + pair] = c * cosine - d * sine;
        kr[base + pair + half] = c * sine + d * cosine;
    }
    for (int i = threadIdx.x; i < E; i += blockDim.x) vr[i] = row[2 * E + i] + bias[2 * E + i];
}

// One row of the score tile through the scaled softmax, in place.
__global__ void softmax_k(float* scores, int keys, float scale) {
    const int row = blockIdx.x;
    float* line = scores + static_cast<size_t>(row) * keys;
    __shared__ float scratch[32];
    float highest = -INFINITY;
    for (int i = threadIdx.x; i < keys; i += blockDim.x) highest = fmaxf(highest, line[i] * scale);
    highest = block_max(highest, scratch);
    float total = 0.0f;
    for (int i = threadIdx.x; i < keys; i += blockDim.x) {
        const float value = expf(line[i] * scale - highest);
        line[i] = value;
        total += value;
    }
    const float inverse = 1.0f / block_sum(total, scratch);
    for (int i = threadIdx.x; i < keys; i += blockDim.x) line[i] *= inverse;
}

// F16 stored weights are widened exactly into the one reusable f32 scratch on
// the encoder's own stream, immediately before the product that reads them.
__global__ void widen_k(const __half* source, float* target, long count) {
    const long i = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) target[i] = __half2float(source[i]);
}

__global__ void bias_residual_k(float* x, const float* g, const float* bias, size_t total, int columns) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < total) x[i] = x[i] + (g[i] + bias[i % columns]);
}

__global__ void bias_gelu_k(const float* g, const float* bias, float* y, size_t total, int columns) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < total) y[i] = gelu(g[i] + bias[i % columns]);
}

__global__ void bias_copy_k(const float* g, const float* bias, float* y, size_t total, int columns) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < total) y[i] = g[i] + bias[i % columns];
}

unsigned blocks(size_t total, int per) { return static_cast<unsigned>((total + per - 1) / per); }

// One weight slot of the device image: an f32 vector, or an F16 matrix whose
// rows are output channels of `columns` values each.
struct Slot {
    std::string name;
    long count;
    int kind;
    int columns;
};

std::vector<Slot> slots(int proj) {
    std::vector<Slot> out;
    auto add = [&](std::string name, long count, int kind, int columns) {
        out.push_back(Slot{std::move(name), count, kind, columns});
    };
    add("v.patch_embd.weight", static_cast<long>(E) * COLUMNS, 1, COLUMNS);
    add("v.patch_embd.weight.1", static_cast<long>(E) * COLUMNS, 1, COLUMNS);
    add("v.patch_embd.bias", E, 0, 0);
    add("v.post_ln.weight", E, 0, 0);
    add("v.post_ln.bias", E, 0, 0);
    add("mm.0.weight", static_cast<long>(MERGER_IN) * MERGER_IN, 1, MERGER_IN);
    add("mm.0.bias", MERGER_IN, 0, 0);
    add("mm.2.weight", static_cast<long>(proj) * MERGER_IN, 1, MERGER_IN);
    add("mm.2.bias", proj, 0, 0);
    for (int l = 0; l < LAYERS; ++l) {
        const std::string p = "v.blk." + std::to_string(l) + ".";
        add(p + "ln1.weight", E, 0, 0);
        add(p + "ln1.bias", E, 0, 0);
        add(p + "attn_qkv.weight", static_cast<long>(3 * E) * E, 1, E);
        add(p + "attn_qkv.bias", 3 * E, 0, 0);
        add(p + "attn_out.weight", static_cast<long>(E) * E, 1, E);
        add(p + "attn_out.bias", E, 0, 0);
        add(p + "ln2.weight", E, 0, 0);
        add(p + "ln2.bias", E, 0, 0);
        add(p + "ffn_up.weight", static_cast<long>(FF) * E, 1, E);
        add(p + "ffn_up.bias", FF, 0, 0);
        add(p + "ffn_down.weight", static_cast<long>(E) * FF, 1, FF);
        add(p + "ffn_down.bias", E, 0, 0);
    }
    return out;
}

// Bytes every weight slot occupies once the arena carves it with its own
// alignment. The arena total and the carving must use this same sum.
size_t slot_bytes(const Slot& slot) {
    // kind 1 is an F16 matrix kept in its stored width; kind 0 is an f32 vector.
    return static_cast<size_t>(slot.count) * (slot.kind == 1 ? sizeof(__half) : sizeof(float));
}

size_t weight_bytes(const std::vector<Slot>& plan) {
    size_t bytes = 0;
    for (const Slot& slot : plan) bytes += up(slot_bytes(slot));
    return bytes;
}

// The widen scratch is one product's worth: the widest matrix of the plan.
size_t widen_elements(const std::vector<Slot>& plan) {
    size_t elements = 0;
    for (const Slot& slot : plan) {
        if (slot.kind == 1 && static_cast<size_t>(slot.count) > elements) elements = static_cast<size_t>(slot.count);
    }
    return elements;
}

// Workspace for `patches` patches and `tokens` image tokens, in f32 elements.
struct Work {
    size_t pixels, columns, patches, x, normed, qkv, q, k, v, attention, g, scores, positions, widen, merger, down;
    size_t total() const {
        return pixels + columns + patches + x + normed + qkv + q + k + v + attention + g + scores + positions + widen +
               merger + down;
    }
};

Work work(int patches, int tokens, int proj, size_t widening) {
    return {static_cast<size_t>(patches) * COLUMNS, static_cast<size_t>(patches) * COLUMNS,
            static_cast<size_t>(patches) * E,        static_cast<size_t>(patches) * E,
            static_cast<size_t>(patches) * E,        static_cast<size_t>(patches) * 3 * E,
            static_cast<size_t>(patches) * E,        static_cast<size_t>(patches) * E,
            static_cast<size_t>(patches) * E,        static_cast<size_t>(patches) * E,
            static_cast<size_t>(patches) * FF,       static_cast<size_t>(BQ) * patches,
            static_cast<size_t>(patches) * E,        widening,
            static_cast<size_t>(tokens) * MERGER_IN, static_cast<size_t>(tokens) * proj};
}

}  // namespace

struct Q4vTensor {
    char name[64];
    long count;
    int kind;  // 0 = f32 vector, 1 = F16 matrix of `columns`-wide rows
    int columns;
};

struct Q4vConfig {
    int projection_dim;
    int max_tokens;
};

namespace {

struct Encoder {
    cudaStream_t stream = nullptr;
    cublasHandle_t blas = nullptr;
    char err[256] = {0};
    int proj = 0, tokens = 0, patches = 0;
    float* arena = nullptr;
    size_t arena_bytes = 0;
    std::vector<unsigned char*> slot_data;
    std::vector<char> uploaded;
    bool broken = false;  // a failed submission may have left the workspace undefined
    float *pixels = nullptr, *columns = nullptr, *patch_out = nullptr, *x = nullptr, *normed = nullptr;
    float *qkv = nullptr, *q = nullptr, *k = nullptr, *v = nullptr, *attention = nullptr, *g = nullptr;
    float *scores = nullptr, *positions = nullptr, *widen = nullptr, *merger = nullptr, *down = nullptr;
    size_t widen_elements = 0;
    // Card memory around this encoder's own allocations, and the card identity
    // reported by q4v_stats. Sampled after device selection and before any
    // allocation, then once the arena is up and at the end of every encode; the
    // minimum is a sample of the peak, not a high-water mark.
    unsigned long long mem_total = 0, mem_free_before = 0, mem_free_min = 0;

    int fail(const char* what, cudaError_t status) {
        broken = true;
        set_error(err, sizeof err, "%s: %s", what, cudaGetErrorString(status));
        return -1;
    }
    int fail_blas(const char* what, cublasStatus_t status) {
        broken = true;
        set_error(err, sizeof err, "%s: cuBLAS status %d", what, static_cast<int>(status));
        return -1;
    }
    // A broken handle refuses further work instead of reusing an undefined arena.
    int unusable(const char* what) {
        if (!broken) return 0;
        set_error(err, sizeof err, "%s: the encoder failed earlier and is unusable", what);
        return -1;
    }

    // The f32 view of one vector slot (norms, biases, patch bias).
    const float* vector_slot(int index) const { return reinterpret_cast<const float*>(slot_data[index]); }
    // The F16 view of one matrix slot, still in its stored width.
    const __half* matrix_slot(int index) const { return reinterpret_cast<const __half*>(slot_data[index]); }

    // out[tokens][rows] = x[tokens][cols] * w[rows][cols]^T, where `index` names an
    // F16 matrix slot. The matrix is widened into the one scratch on this stream
    // first, so the product reads f32 operands and the scratch is reused only
    // after the previous product on the same stream has been enqueued in order.
    int project(int index, const float* src, float* out, int tokens, int rows, int cols, float beta) {
        const size_t count = static_cast<size_t>(rows) * cols;
        if (count > widen_elements) return fail("projection", cudaErrorInvalidValue);
        widen_k<<<static_cast<unsigned>((count + 255) / 256), 256, 0, stream>>>(matrix_slot(index), widen,
                                                                              static_cast<long>(count));
        const float one = 1.0f;
        const cublasStatus_t status = cublasSgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, rows, tokens, cols, &one, widen,
                                                  cols, src, cols, &beta, out, rows);
        return status == CUBLAS_STATUS_SUCCESS ? 0 : fail_blas("projection", status);
    }

    void release() {
        if (blas) cublasDestroy(blas);
        if (stream) cudaStreamDestroy(stream);
        if (arena) cudaFree(arena);
        blas = nullptr;
        stream = nullptr;
        arena = nullptr;
    }
};

}  // namespace

extern "C" {

int q4v_abi(void) { return ABI; }

int q4v_tensors(int projection_dim, Q4vTensor* out, int capacity) {
    if (projection_dim <= 0 || projection_dim > 65536) return -1;
    const std::vector<Slot> plan = slots(projection_dim);
    if (!out || capacity < static_cast<int>(plan.size())) return static_cast<int>(plan.size());
    for (size_t i = 0; i < plan.size(); ++i) {
        std::memset(&out[i], 0, sizeof(Q4vTensor));
        std::snprintf(out[i].name, sizeof out[i].name, "%s", plan[i].name.c_str());
        out[i].count = plan[i].count;
        out[i].kind = plan[i].kind;
        out[i].columns = plan[i].columns;
    }
    return static_cast<int>(plan.size());
}

int q4v_plan(const Q4vConfig* config, long* weight_elements, long* workspace_bytes, long* total_bytes) {
    if (!config || config->projection_dim <= 0 || config->max_tokens < 4) return -1;
    const std::vector<Slot> plan = slots(config->projection_dim);
    long weights = 0;
    for (const Slot& slot : plan) weights += slot.count;
    const Work w = work(config->max_tokens * MERGE * MERGE, config->max_tokens, config->projection_dim,
                        widen_elements(plan));
    if (weight_elements) *weight_elements = weights;
    if (workspace_bytes) *workspace_bytes = static_cast<long>(w.total() * sizeof(float));
    if (total_bytes) *total_bytes = static_cast<long>(weight_bytes(plan) + w.total() * sizeof(float));
    return 0;
}

int q4v_open(const Q4vConfig* config, void** handle, char* err, int err_size) {
    if (!handle) {
        set_error(err, err_size, "no handle");
        return -1;
    }
    *handle = nullptr;
    if (!config || config->projection_dim <= 0) {
        set_error(err, err_size, "invalid geometry");
        return -1;
    }
    if (config->max_tokens < 4) {
        set_error(err, err_size, "the token cap is below the pilot floor");
        return -1;
    }
    int devices = 0;
    cudaError_t status = cudaGetDeviceCount(&devices);
    if (status != cudaSuccess) {
        set_error(err, err_size, "cudaGetDeviceCount: %s", cudaGetErrorString(status));
        return -1;
    }
    // One card only: the caller narrows CUDA_VISIBLE_DEVICES to the approved UUID.
    if (devices != 1) {
        set_error(err, err_size, "the encoder needs exactly one visible card, %d visible", devices);
        return -1;
    }
    if ((status = cudaSetDevice(0)) != cudaSuccess) {
        set_error(err, err_size, "cudaSetDevice: %s", cudaGetErrorString(status));
        return -1;
    }
    Encoder* encoder = new Encoder();
    size_t free_bytes = 0, total_bytes = 0;
    if (cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess) {
        encoder->mem_free_before = free_bytes;
        encoder->mem_total = total_bytes;
        encoder->mem_free_min = free_bytes;
    }
    encoder->proj = config->projection_dim;
    encoder->tokens = config->max_tokens;
    encoder->patches = config->max_tokens * MERGE * MERGE;
    if (cudaStreamCreateWithFlags(&encoder->stream, cudaStreamNonBlocking) != cudaSuccess ||
        cublasCreate(&encoder->blas) != CUBLAS_STATUS_SUCCESS ||
        cublasSetStream(encoder->blas, encoder->stream) != CUBLAS_STATUS_SUCCESS ||
        // Plain FP32 SGEMM: the ggml F16-operand/F32-accumulate ladder, no TF32.
        cublasSetMathMode(encoder->blas, CUBLAS_DEFAULT_MATH) != CUBLAS_STATUS_SUCCESS) {
        set_error(err, err_size, "cannot create the encoder's stream and product handle");
        encoder->release();
        delete encoder;
        return -1;
    }
    const std::vector<Slot> plan = slots(encoder->proj);
    const Work w = work(encoder->patches, encoder->tokens, encoder->proj, widen_elements(plan));
    const size_t bytes = weight_bytes(plan) + w.total() * sizeof(float);
    status = cudaMalloc(reinterpret_cast<void**>(&encoder->arena), bytes);
    if (status != cudaSuccess) {
        set_error(err, err_size, "cudaMalloc %zu bytes: %s", bytes, cudaGetErrorString(status));
        encoder->release();
        delete encoder;
        return -1;
    }
    encoder->arena_bytes = bytes;
    size_t offset = 0;
    encoder->slot_data.resize(plan.size());
    encoder->uploaded.assign(plan.size(), 0);
    for (size_t i = 0; i < plan.size(); ++i) {
        encoder->slot_data[i] = reinterpret_cast<unsigned char*>(encoder->arena) + offset;
        offset += up(slot_bytes(plan[i]));
    }
    auto next = [&](size_t elements) {
        float* p = encoder->arena + offset / sizeof(float);
        offset += elements * sizeof(float);
        return p;
    };
    encoder->pixels = next(w.pixels);
    encoder->columns = next(w.columns);
    encoder->patch_out = next(w.patches);
    encoder->x = next(w.x);
    encoder->normed = next(w.normed);
    encoder->qkv = next(w.qkv);
    encoder->q = next(w.q);
    encoder->k = next(w.k);
    encoder->v = next(w.v);
    encoder->attention = next(w.attention);
    encoder->g = next(w.g);
    encoder->scores = next(w.scores);
    encoder->positions = next(w.positions);
    encoder->widen = next(w.widen);
    encoder->widen_elements = w.widen;
    encoder->merger = next(w.merger);
    encoder->down = next(w.down);
    // The arena is the largest step this handle takes; record the card reading now.
    if (cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess && free_bytes < encoder->mem_free_min) {
        encoder->mem_free_min = free_bytes;
    }
    if (offset > bytes) {
        set_error(err, err_size, "the arena carve is %zu bytes, the allocation is %zu", offset, bytes);
        encoder->release();
        delete encoder;
        return -1;
    }
    *handle = encoder;
    return 0;
}

int q4v_upload(void* handle, int index, const float* host, long count) {
    Encoder* encoder = static_cast<Encoder*>(handle);
    if (!encoder) return -1;
    const std::vector<Slot> plan = slots(encoder->proj);
    if (index < 0 || index >= static_cast<int>(plan.size())) {
        set_error(encoder->err, sizeof encoder->err, "weight slot %d is outside the plan", index);
        return -1;
    }
    if (!host || count != plan[index].count) {
        set_error(encoder->err, sizeof encoder->err, "%s: %ld values, expected %ld", plan[index].name.c_str(), count,
                  plan[index].count);
        return -1;
    }
    if (encoder->unusable("weight upload")) return -1;
    // The caller's buffer dies as soon as this returns, so the copy goes on this
    // encoder's own stream and the stream is synchronized before the slot counts
    // as uploaded: a pageable cudaMemcpy may return while the staging copy is
    // still in flight, and the default stream is not ordered against this one.
    // A matrix slot takes the projector's own F16 bytes; a vector slot takes f32.
    const size_t bytes = slot_bytes(plan[index]);
    cudaError_t status =
        cudaMemcpyAsync(encoder->slot_data[index], host, bytes, cudaMemcpyHostToDevice, encoder->stream);
    if (status != cudaSuccess) return encoder->fail("weight upload", status);
    status = cudaStreamSynchronize(encoder->stream);
    if (status != cudaSuccess) return encoder->fail("weight upload", status);
    encoder->uploaded[index] = 1;
    return 0;
}

int q4v_finish(void* handle, char* err, int err_size) {
    Encoder* encoder = static_cast<Encoder*>(handle);
    if (!encoder) {
        set_error(err, err_size, "no handle");
        return -1;
    }
    if (encoder->unusable("weight review")) return -1;
    const std::vector<Slot> plan = slots(encoder->proj);
    for (size_t i = 0; i < plan.size(); ++i) {
        if (!encoder->uploaded[i]) {
            set_error(err, err_size, "weight slot %s was not uploaded", plan[i].name.c_str());
            return -1;
        }
    }
    const cudaError_t status = cudaStreamSynchronize(encoder->stream);
    if (status != cudaSuccess) {
        set_error(err, err_size, "weight upload: %s", cudaGetErrorString(status));
        return -1;
    }
    return 0;
}

int q4v_encode(void* handle, const float* pixels, int width, int height, const float* positions, float* out,
               long out_elements) {
    Encoder* encoder = static_cast<Encoder*>(handle);
    if (!encoder) return -1;
    if (width % (PATCH * MERGE) != 0 || height % (PATCH * MERGE) != 0) {
        set_error(encoder->err, sizeof encoder->err, "the image grid is not a multiple of 32 pixels");
        return -1;
    }
    const int px = width / PATCH;
    const int n = px * (height / PATCH);
    if (n > encoder->patches) {
        set_error(encoder->err, sizeof encoder->err, "%dx%d is %d patches, the encoder is capped at %d", width, height,
                  n, encoder->patches);
        return -1;
    }
    const int tokens = n / (MERGE * MERGE);
    const long expected = static_cast<long>(tokens) * encoder->proj;
    if (!pixels || !positions || !out || out_elements != expected) {
        set_error(encoder->err, sizeof encoder->err, "the embedding needs %ld values", expected);
        return -1;
    }
    if (encoder->unusable("encode")) return -1;
    Encoder& e = *encoder;
    const float* bpatch = e.vector_slot(2);
    const int first_layer = 9;
    // Both caller buffers are gone when this returns, whatever the result: enqueue
    // them on this encoder's stream, then synchronize once before any early return
    // so nothing is still reading host memory.
    cudaError_t status = cudaMemcpyAsync(e.pixels, pixels, static_cast<size_t>(width) * height * 3 * sizeof(float),
                                         cudaMemcpyHostToDevice, e.stream);
    if (status != cudaSuccess) return e.fail("pixel upload", status);
    status = cudaMemcpyAsync(e.positions, positions, static_cast<size_t>(n) * E * sizeof(float), cudaMemcpyHostToDevice,
                             e.stream);
    if (status != cudaSuccess) {
        (void) cudaStreamSynchronize(e.stream);  // drain the first copy before the buffers die
        return e.fail("position upload", status);
    }
    status = cudaStreamSynchronize(e.stream);
    if (status != cudaSuccess) return e.fail("upload", status);
    im2col_k<<<n, 128, 0, e.stream>>>(e.pixels, e.columns, width, height, px);
    // Two separate patch convolutions, each with its own accumulation, then the
    // product's beta=1 add of the second result into the first.
    if (e.project(0, e.columns, e.patch_out, n, E, COLUMNS, 0.0f)) return -1;
    if (e.project(1, e.columns, e.patch_out, n, E, COLUMNS, 1.0f)) return -1;
    embed_k<<<n, 256, 0, e.stream>>>(e.patch_out, bpatch, e.positions, e.x, px);

    const float scale = 1.0f / std::sqrt(static_cast<float>(DH));
    const float one = 1.0f, zero = 0.0f;
    for (int layer = 0; layer < LAYERS; ++layer) {
        const int at = first_layer + layer * 12;
        const float* ln1w = e.vector_slot(at + 0);
        const float* ln1b = e.vector_slot(at + 1);
        const float* bqkv = e.vector_slot(at + 3);
        const float* bo = e.vector_slot(at + 5);
        const float* ln2w = e.vector_slot(at + 6);
        const float* ln2b = e.vector_slot(at + 7);
        const float* bup = e.vector_slot(at + 9);
        const float* bdown = e.vector_slot(at + 11);
        layernorm_k<<<n, 256, 0, e.stream>>>(e.x, ln1w, ln1b, e.normed);
        if (e.project(at + 2, e.normed, e.qkv, n, 3 * E, E, 0.0f)) return -1;
        qkv_epilogue_k<<<n, 256, 0, e.stream>>>(e.qkv, bqkv, e.q, e.k, e.v, px);
        // Full unmasked attention, one head and one query tile at a time:
        // scores[rows][n] then attention_out = scores * V, both f32 cuBLAS.
        for (int head = 0; head < NH; ++head) {
            const size_t off = static_cast<size_t>(head) * DH;
            for (int q0 = 0; q0 < n; q0 += BQ) {
                const int rows = q0 + BQ <= n ? BQ : n - q0;
                const float* query = e.q + off + static_cast<size_t>(q0) * E;
                const float* key = e.k + off;
                cublasStatus_t gemm = cublasSgemm(e.blas, CUBLAS_OP_T, CUBLAS_OP_N, n, rows, DH, &one, key, E, query,
                                                  E, &zero, e.scores, n);
                if (gemm != CUBLAS_STATUS_SUCCESS) return e.fail_blas("scores", gemm);
                softmax_k<<<rows, 256, 0, e.stream>>>(e.scores, n, scale);
                // C' = C^T is DH x rows: cuBLAS reads the row-major V as its own
                // transpose (DH x n, ld = E) without a transpose flag, and the
                // row-major scores as n x rows (ld = n), also untransposed.
                gemm = cublasSgemm(e.blas, CUBLAS_OP_N, CUBLAS_OP_N, DH, rows, n, &one, e.v + off, E, e.scores, n,
                                   &zero, e.attention + off + static_cast<size_t>(q0) * E, E);
                if (gemm != CUBLAS_STATUS_SUCCESS) return e.fail_blas("attention mix", gemm);
            }
        }
        if (e.project(at + 4, e.attention, e.g, n, E, E, 0.0f)) return -1;
        bias_residual_k<<<blocks(static_cast<size_t>(n) * E, 256), 256, 0, e.stream>>>(e.x, e.g, bo,
                                                                                     static_cast<size_t>(n) * E, E);
        layernorm_k<<<n, 256, 0, e.stream>>>(e.x, ln2w, ln2b, e.normed);
        if (e.project(at + 8, e.normed, e.g, n, FF, E, 0.0f)) return -1;
        // The activation narrows in place: `normed` holds one E-wide row per patch.
        bias_gelu_k<<<blocks(static_cast<size_t>(n) * FF, 256), 256, 0, e.stream>>>(e.g, bup, e.g,
                                                                                   static_cast<size_t>(n) * FF, FF);
        if (e.project(at + 10, e.g, e.normed, n, E, FF, 0.0f)) return -1;
        bias_residual_k<<<blocks(static_cast<size_t>(n) * E, 256), 256, 0, e.stream>>>(e.x, e.normed, bdown,
                                                                                     static_cast<size_t>(n) * E, E);
    }
    const float* postw = e.vector_slot(3);
    const float* postb = e.vector_slot(4);
    const float* bm0 = e.vector_slot(6);
    const float* bm2 = e.vector_slot(8);
    layernorm_k<<<n, 256, 0, e.stream>>>(e.x, postw, postb, e.normed);
    // The 2x2 merge is a reinterpretation of `[patches][E]` as `[tokens][4E]`.
    if (e.project(5, e.normed, e.merger, tokens, MERGER_IN, MERGER_IN, 0.0f)) return -1;
    bias_gelu_k<<<blocks(static_cast<size_t>(tokens) * MERGER_IN, 256), 256, 0, e.stream>>>(
        e.merger, bm0, e.merger, static_cast<size_t>(tokens) * MERGER_IN, MERGER_IN);
    if (e.project(7, e.merger, e.down, tokens, e.proj, MERGER_IN, 0.0f)) return -1;
    bias_copy_k<<<blocks(static_cast<size_t>(tokens) * e.proj, 256), 256, 0, e.stream>>>(
        e.down, bm2, e.down, static_cast<size_t>(tokens) * e.proj, e.proj);
    // In-flight memory sample: the queue still holds every product and the final
    // readback, so this reading sees what they drive the allocator to. It is one
    // host query folded into the handle's sampled minimum - not a continuous
    // high-water mark - and it is inside the reported encode time.
    {
        size_t free_bytes = 0, total_bytes = 0;
        if (cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess && free_bytes < e.mem_free_min) {
            e.mem_free_min = free_bytes;
        }
    }
    if ((status = cudaStreamSynchronize(e.stream)) != cudaSuccess) return e.fail("encode", status);
    if ((status = cudaGetLastError()) != cudaSuccess) return e.fail("encode", status);
    status = cudaMemcpy(out, e.down, static_cast<size_t>(out_elements) * sizeof(float), cudaMemcpyDeviceToHost);
    if (status != cudaSuccess) return e.fail("embedding download", status);
    return 0;
}

int q4v_stats(void* handle, unsigned long long* arena_bytes, unsigned long long* mem_total,
              unsigned long long* mem_free_before, unsigned long long* mem_free_now, unsigned long long* mem_free_min,
              char* device_name, int name_size) {
    Encoder* encoder = static_cast<Encoder*>(handle);
    if (!encoder) return -1;
    if (arena_bytes) *arena_bytes = encoder->arena_bytes;
    if (mem_total) *mem_total = encoder->mem_total;
    if (mem_free_before) *mem_free_before = encoder->mem_free_before;
    if (mem_free_min) *mem_free_min = encoder->mem_free_min;
    if (mem_free_now) {
        size_t free_bytes = 0, total_bytes = 0;
        if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess) return encoder->fail("memory reading", cudaGetLastError());
        *mem_free_now = free_bytes;
    }
    if (device_name && name_size > 0) {
        char bus[64] = {0};
        cudaDeviceGetPCIBusId(bus, sizeof bus, 0);
        cudaDeviceProp properties{};
        cudaGetDeviceProperties(&properties, 0);
        std::snprintf(device_name, static_cast<size_t>(name_size), "%s|%s", properties.name, bus);
    }
    return 0;
}

const char* q4v_error(void* handle) {
    Encoder* encoder = static_cast<Encoder*>(handle);
    return encoder ? encoder->err : "no handle";
}

void q4v_close(void* handle) {
    Encoder* encoder = static_cast<Encoder*>(handle);
    if (!encoder) return;
    if (encoder->stream) cudaStreamSynchronize(encoder->stream);
    encoder->release();
    delete encoder;
}

}  // extern "C"
