// IQ2_S (type 22, 256 values / 82 bytes) and IQ3_XXS (type 18, 256 / 98) decode.
// Family leaf for #124's frozen seam: only decode_<dtype>(block, lane) -> float.
// Layout and scale rules follow the pinned CPU reference src/kernels.rs
// (sha256 14d1b3d9871f553118ea98b7045dbc95e3d62d4f83f1c45c7bc16cfed5b8c1a7).
#pragma once
#include "row_common.cuh"
#include "iq2_iq3_tables.cuh"

namespace daflash_cuda_row {

// lane 0..7: one 8-lane grid slot. `lane_in_slot` is the sign-mask bit index.
DAFLASH_ROW_HD float decode_iq2_s(const unsigned char* block, unsigned int lane) {
    unsigned int slot = lane >> 3;
    unsigned int group = slot >> 2;
    unsigned int sub = slot & 3u;
    unsigned int lane_in_slot = lane & 7u;
    float d = f16_to_f32(load_le16(block));
    unsigned int hi = block[66 + group];
    unsigned int index = (unsigned int)block[2 + slot] | (((hi >> (2u * sub)) & 3u) << 8);
    unsigned char signs = block[34 + slot];
    unsigned int scale_byte = block[74 + group];
    float scale = d * (0.5f + (float)((scale_byte >> (4u * (sub >> 1))) & 15u)) * 0.25f;
    unsigned long long grid = kIq2sGrid[index];
    unsigned char q = (unsigned char)((grid >> (8u * lane_in_slot)) & 0xffu);
    float w = scale * (float)q;
    return ((signs >> lane_in_slot) & 1u) ? -w : w;
}

// lane 0..3 per 4-lane plane; subgroup = lane / 8, plane = (lane % 8) / 4.
DAFLASH_ROW_HD float decode_iq3_xxs(const unsigned char* block, unsigned int lane) {
    unsigned int group = lane >> 5;
    unsigned int rem = lane & 31u;
    unsigned int sub = rem >> 3;
    unsigned int plane = (rem >> 2) & 1u;
    unsigned int lane_in_plane = rem & 3u;
    float d = f16_to_f32(load_le16(block));
    unsigned int aux = load_le32(block + 66 + 4 * group);
    float scale = d * (0.5f + (float)(aux >> 28)) * 0.5f;
    unsigned char signs7 = (unsigned char)((aux >> (7u * sub)) & 127u);
    unsigned char signs =
        (unsigned char)(signs7 | (unsigned char)((__builtin_popcount((unsigned int)signs7) & 1u) << 7));
    unsigned int start = 2 + 8 * group + 2 * sub;
    unsigned int grid = kIq3xxsGrid[block[start + plane]];
    unsigned char q = (unsigned char)((grid >> (8u * lane_in_plane)) & 0xffu);
    float w = scale * (float)q;
    return ((signs >> (4u * plane + lane_in_plane)) & 1u) ? -w : w;
}

}  // namespace daflash_cuda_row
