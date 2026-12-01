#pragma once

#include "row_common.cuh"

namespace daflash_cuda_row {

// Q2_0 (type 42): a little-endian half scale and sixteen byte-major codes.
// Each payload byte covers four adjacent lanes, from its lowest pair upward.
DAFLASH_ROW_HD float decode_q2_0(const unsigned char* block, unsigned int lane) {
    const unsigned int packed = block[2u + lane / 4u];
    const int code = static_cast<int>((packed >> (2u * (lane % 4u))) & 3u) - 1;
    return static_cast<float>(code) * f16_to_f32(load_le16(block));
}

// Q6_K (type 14): each 128-lane half has four 32-lane planes. A signed
// scale applies to each group of 16 consecutive lanes in the logical row.
DAFLASH_ROW_HD float decode_q6_k(const unsigned char* block, unsigned int lane) {
    const unsigned int half = lane / 128u;
    const unsigned int plane = (lane / 32u) % 4u;
    const unsigned int cell = lane % 32u;
    const unsigned int low = block[64u * half + 32u * (plane % 2u) + cell];
    const unsigned int high = block[128u + 32u * half + cell];
    const unsigned int nibble = (low >> (4u * (plane / 2u))) & 15u;
    const unsigned int pair = (high >> (2u * plane)) & 3u;
    const int code = static_cast<int>(nibble | (pair << 4u)) - 32;
    const int scale_byte = block[192u + lane / 16u];
    const int scale = scale_byte - (scale_byte >= 128 ? 256 : 0);
    const float d = f16_to_f32(load_le16(block + 208u));
    return (d * static_cast<float>(scale)) * static_cast<float>(code);
}

}  // namespace daflash_cuda_row
