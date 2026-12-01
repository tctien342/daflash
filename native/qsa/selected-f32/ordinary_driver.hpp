#pragma once

#include "selected_f32.cuh"

#include <array>
#include <cstddef>
#include <optional>

#include <cuda.h>

namespace ordinary_qsa::observation_prep {

using daflash::qsa_selected_f32::Extents;

// Order of the eight pointer arguments after the by-value Extents.
enum class Role : std::size_t {
    rows, cells, query, key, value, pregate, scores, status, count
};
inline constexpr std::size_t roles = static_cast<std::size_t>(Role::count);

// Caller-described allocation envelope and a payload range within it.
// These integers do not attest allocation identity, residency, or lifetime.
struct BorrowedSpan {
    CUdeviceptr base;
    std::size_t capacity_bytes;
    std::size_t payload_offset;
    std::size_t payload_bytes;
};
using BorrowedSpans = std::array<BorrowedSpan, roles>;

// Inert values only. No callable entry, argument-storage pointers, dispatch
// permit, or operation evidence. The caller retains ownership of every span.
struct PreparedArguments {
    Extents extents;
    std::array<CUdeviceptr, roles> payloads;
    unsigned grid_x;  // Other grid dimensions are 1.
    unsigned block_x; // Other block dimensions are 1.
    unsigned dynamic_shared_bytes;
};

// Check geometry, exact payload lengths, alignment and declared byte ranges.
// Require room for private guards; do not read guard bytes or borrow K/V data
// via a host image. Success does not authorize any operation.
[[nodiscard]] std::optional<PreparedArguments>
prepare_ordinary_arguments(const Extents& extents, const BorrowedSpans& spans) noexcept;

} // namespace ordinary_qsa::observation_prep
