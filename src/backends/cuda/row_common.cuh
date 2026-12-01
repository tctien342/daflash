// #124 shared scalar row helpers and the single serial dot body.
// Host C++17 and the installed Apple Clang CUDA frontend compile this text.
// No CUDA header, no inline asm, no dynamic dispatch.
#ifndef DAFLASH_CUDA_SCALAR_ROW_COMMON_CUH
#define DAFLASH_CUDA_SCALAR_ROW_COMMON_CUH

// The __CUDACC__ branch is kept for other toolchains but is not a tested or
// claimed compiler here; only Apple Clang's CUDA frontend was probed, and only
// for LLVM IR, never for PTX, a binary or a device run.
#if defined(__CUDA__) || defined(__CUDACC__)
#define DAFLASH_ROW_HD __attribute__((device)) inline
#define DAFLASH_ROW_ENTRY __attribute__((global))
#else
#define DAFLASH_ROW_HD static inline
#define DAFLASH_ROW_ENTRY
#endif

namespace daflash_cuda_row {

DAFLASH_ROW_HD unsigned short load_le16(const unsigned char* p) {
    return static_cast<unsigned short>(
        static_cast<unsigned int>(p[0]) | (static_cast<unsigned int>(p[1]) << 8));
}

DAFLASH_ROW_HD unsigned int load_le32(const unsigned char* p) {
    return static_cast<unsigned int>(p[0]) | (static_cast<unsigned int>(p[1]) << 8) |
           (static_cast<unsigned int>(p[2]) << 16) | (static_cast<unsigned int>(p[3]) << 24);
}

DAFLASH_ROW_HD float f32_from_bits(unsigned int bits) {
    // ISO C++17 does not define reading an inactive union member. Copy the
    // bit pattern into a live float through the compiler builtin instead.
    static_assert(sizeof(float) == sizeof(unsigned int),
                  "binary32 float and unsigned int must be the same size");
    float value;
    __builtin_memcpy(&value, &bits, sizeof(bits));
    return value;
}

DAFLASH_ROW_HD float f16_to_f32(unsigned short half) {
    const unsigned int sign = (static_cast<unsigned int>(half) & 0x8000u) << 16;
    const unsigned int exponent = (static_cast<unsigned int>(half) >> 10) & 0x1Fu;
    const unsigned int mantissa = static_cast<unsigned int>(half) & 0x3FFu;
    if (exponent == 0) {
        if (mantissa == 0) return f32_from_bits(sign);
        unsigned int m = mantissa;
        int shift = 0;
        while ((m & 0x400u) == 0) {
            m <<= 1;
            ++shift;
        }
        const unsigned int e = 127u - 15u + 1u - static_cast<unsigned int>(shift);
        return f32_from_bits(sign | (e << 23) | ((m & 0x3FFu) << 13));
    }
    if (exponent == 31u) return f32_from_bits(sign | 0x7F800000u | (mantissa << 13));
    return f32_from_bits(sign | ((exponent - 15u + 127u) << 23) | (mantissa << 13));
}

// One contiguous stored row, block/lane order, f32 multiply then add.
// BlockValues and BlockBytes are compile-time geometry from manifest::DType.
// Decode is a compile-time decoder, never a runtime function pointer object.
template <unsigned int BlockValues, unsigned int BlockBytes,
          float (*Decode)(const unsigned char*, unsigned int)>
DAFLASH_ROW_HD float row_dot_serial(const unsigned char* packed, const float* input,
                                    unsigned int blocks) {
    float sum = 0.0f;
    for (unsigned int b = 0; b < blocks; ++b) {
        const unsigned long long block_offset =
            static_cast<unsigned long long>(b) * static_cast<unsigned long long>(BlockBytes);
        const unsigned long long input_offset =
            static_cast<unsigned long long>(b) * static_cast<unsigned long long>(BlockValues);
        for (unsigned int lane = 0; lane < BlockValues; ++lane) {
            const float weight = Decode(packed + block_offset, lane);
            const float activation = input[static_cast<unsigned long long>(input_offset) + lane];
            sum += weight * activation;
        }
    }
    return sum;
}

}  // namespace daflash_cuda_row

#endif
