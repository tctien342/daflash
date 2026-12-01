// Scalar IQ4 packed-lane decoding for the CUDA packed-row family.
//
// Contracts: KER-01 / KER-04 / DEV-02. Source + host arithmetic only. This
// leaf defines the two IQ4 lane decoders and their codebook; it defines no
// extern "C" symbol, no dot wrapper, no launch, no registration, no selector
// and no CUDA header, and it validates nothing: the caller (#124) owns the
// row ABI, checked spans and the shared serial dot.
//
// Block layouts are the GGML GGUF definitions used by the pinned CPU row
// kernels (src/kernels.rs 14d1b3d9871f553118ea98b7045dbc95e3d62d4f83f1c45c7bc16cfed5b8c1a7,
// src/manifest.rs 75c07ad7c28c6df4c04af2d0ba517ebd72a0cd79c912ba4bbdbfec3507a596ac):
//
//   IQ4_NL, GGML type 20: 32 values in 18 bytes. Little-endian binary16 d at
//   bytes 0..1, then 16 quant bytes qs. Value j (0..15) is the low nibble of
//   qs[j]; value j+16 is the high nibble of qs[j]. weight = d * codebook[nibble].
//
//   IQ4_XS, GGML type 23: 256 values in 136 bytes. Little-endian binary16 d at
//   bytes 0..1, 16 bits of high group-scale bits at bytes 2..3, four bytes of
//   low group-scale nibbles at bytes 4..7, then 128 quant bytes at 8..135.
//   Group g (0..7) covers values 32g..32g+31 and reads its 16 quant bytes at
//   8+16g. scale(g) = (low nibble of byte 4+g/2, nibble g%2)
//                 | ((((high_bits >> 2g) & 3) << 4))  - 32, in [-32, 31].
//   Value 32g+j is the low nibble of that group's qs[j]; 32g+j+16 is the high
//   nibble. weight = (d * scale(g)) * codebook[nibble].
//
// Codebook copied from GGML at commit 918fe468dbaae80bcdaf975c1b368023f2578ead
// (`ggml/src/ggml-quants.c`, kvalues_iq4nl). Copyright (c) 2023-2026 The ggml
// authors; MIT licence retained by the repository as src/kernels/GGML-LICENSE,
// sha256 94f29bbed6a22c35b992c5c6ebf0e7c92f13b836b90f36f461c9cf2f0f1d010d.
// The table is immutable constexpr data in this header: no runtime
// initialisation, no owned buffer and no dependency outside this source tree.
//
// Numerics: every decoded value is a product of a binary16 scale (<= 11
// significant bits), an integer group scale (<= 5 bits) and a codebook entry
// (<= 7 bits), so the value itself is exact in binary32. The caller's dot must
// still multiply and add separately in row order; this leaf performs no
// accumulation and makes no fused-operation assumption.
#ifndef DAFLASH_CUDA_SCALAR_IQ4_CUH
#define DAFLASH_CUDA_SCALAR_IQ4_CUH

#include "row_common.cuh"

namespace daflash_cuda_row {

// Block geometry is the caller's manifest::DType::block() pair (32/18 for
// type 20, 256/136 for type 23) and is passed to the shared row template at
// the call site; this header intentionally declares no geometry constants so
// that an unused-constant warning cannot depend on how a caller instantiates
// it.

// GGML kvalues_iq4nl at 918fe468; keep in the pinned order.
// NVCC device code indexes this table at runtime, so give it device storage.
#if defined(__NVCC__) && defined(__CUDACC__)
static __attribute__((device)) __attribute__((constant)) const signed char kIq4Codebook[16] = {
#else
constexpr signed char kIq4Codebook[16] = {
#endif
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
};

// One IQ4_NL value. `lane` is the zero-based value index inside one 18-byte
// stored block, 0 <= lane < 32. Bytes may be unaligned.
DAFLASH_ROW_HD float decode_iq4_nl(const unsigned char* block, unsigned int lane) {
    const float scale = f16_to_f32(load_le16(block));
    const unsigned int quant = block[2 + (lane & 15u)];
    const unsigned int nibble = (lane < 16u) ? (quant & 0x0Fu) : (quant >> 4);
    return scale * static_cast<float>(kIq4Codebook[nibble]);
}

// One IQ4_XS value. `lane` is the zero-based value index inside one 136-byte
// stored block, 0 <= lane < 256. Bytes may be unaligned.
DAFLASH_ROW_HD float decode_iq4_xs(const unsigned char* block, unsigned int lane) {
    const unsigned int group = lane >> 5;         // 0..7
    const unsigned int in_group = lane & 31u;     // 0..31
    const unsigned int plane = in_group >> 4;     // 0 low nibbles, 1 high
    const float scale = f16_to_f32(load_le16(block));
    const unsigned int high_bits = load_le16(block + 2);
    const unsigned int low_nibble =
        (static_cast<unsigned int>(block[4 + (group >> 1)]) >> (4 * (group & 1u))) & 0x0Fu;
    const unsigned int group_scale = low_nibble | (((high_bits >> (2 * group)) & 0x3u) << 4);
    const int biased = static_cast<int>(group_scale) - 32;
    const unsigned int quant = block[8 + (group << 4) + (in_group & 15u)];
    const unsigned int nibble = (quant >> (4 * plane)) & 0x0Fu;
    return (scale * static_cast<float>(biased)) * static_cast<float>(kIq4Codebook[nibble]);
}

}  // namespace daflash_cuda_row

#endif  // DAFLASH_CUDA_SCALAR_IQ4_CUH
