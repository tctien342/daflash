// Test-only probe. Build against the same pinned GGML libraries as quant-dot.
#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-quants.h"

#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

static float from_bits(uint32_t bits) {
    float x;
    std::memcpy(&x, &bits, sizeof(x));
    return x;
}

static void dump(const char *case_name, const char *path, const block_q8_0 &block) {
    std::printf("%s/%s: ", case_name, path);
    const auto *bytes = reinterpret_cast<const unsigned char *>(&block);
    for (size_t i = 0; i < sizeof(block); ++i) {
        std::printf("%02x", unsigned(bytes[i]));
    }
    std::putchar('\n');
}

static void probe(const char *name, const float (&x)[32]) {
    block_q8_0 native{}, ref{}, x86{};
    ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float(x, &native, 32);
    quantize_row_q8_0_ref(x, &ref, 32);

    // Source transcription of the pinned x86 AVX2 arithmetic for finite inputs;
    // this is not an execution of the x86 kernel. nearbyint uses FE_TONEAREST.
    float max = 0;
    for (float value : x) {
        max = std::fmax(max, std::fabs(value));
    }
    x86.d = ggml_fp32_to_fp16(max / 127.0f);
    const float id = max != 0.0f ? 127.0f / max : 0.0f;
    for (size_t i = 0; i < 32; ++i) {
        x86.qs[i] = static_cast<int8_t>(std::nearbyint(x[i] * id));
    }
    dump(name, "native", native);
    dump(name, "scalar-ref", ref);
    dump(name, "x86-source", x86);

    if (std::strcmp(name, "reciprocal") == 0) {
        // Weight picks the two asymmetric lanes with opposite signs.
        block_q8_0 weight{};
        weight.d = ggml_fp32_to_fp16(1.0f);
        weight.qs[1] = 1;
        weight.qs[2] = -1;
        auto dot = ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->vec_dot;
        float native_out = 0, x86_out = 0;
        dot(32, &native_out, 0, &weight, 0, &native, 0, 1);
        dot(32, &x86_out, 0, &weight, 0, &x86, 0, 1);
        std::printf("reciprocal/vec_dot on this CPU: native-act %.9g; x86-source-act %.9g\n",
                    native_out, x86_out);
    }
}

int main() {
    if (std::fesetround(FE_TONEAREST) != 0) {
        return 1;
    }
    ggml_cpu_init();
    const float max = from_bits(0x3e99999a);
    const float lane = from_bits(0x3b6836d4);
    probe("reciprocal", {max, lane, -lane});
    probe("ties", {127.0f/128, -127.0f/128, 0.5f/128, -0.5f/128, 1.5f/128, -1.5f/128});
    probe("zero", {-0.0f});
}
