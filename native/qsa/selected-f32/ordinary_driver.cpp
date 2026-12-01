#include "ordinary_driver.hpp"

#include <limits>

namespace ordinary_qsa::observation_prep {
namespace {
using namespace daflash::qsa_selected_f32;

constexpr std::size_t alignment = 16;
constexpr std::size_t guard_bytes = 16;
constexpr std::size_t kv_cell_bytes = kKvHeads * kHeadWidth * sizeof(float);
static_assert(std::numeric_limits<CUdeviceptr>::is_integer &&
              !std::numeric_limits<CUdeviceptr>::is_signed &&
              std::numeric_limits<CUdeviceptr>::digits >=
                  std::numeric_limits<std::size_t>::digits);

struct Range {
    CUdeviceptr first;
    CUdeviceptr end;

    bool overlaps(const Range& other) const noexcept {
        return first < other.end && other.first < end;
    }

    bool same_as(const Range& other) const noexcept {
        return first == other.first && end == other.end;
    }
};

struct CheckedSpan {
    Range allocation;
    Range footprint;
    CUdeviceptr payload;
};

bool geometry(const Extents& e) noexcept {
    const auto n = e.rows;
    return (n == 1 || n == 2 || n == kMaxRows) && e.row_records == n &&
           e.cell_records >= n && e.cell_records <= n * kMaxSelected &&
           e.key_cells == kStorageCells && e.value_cells == kStorageCells &&
           e.query_f32 == n * kRowWords && e.context_f32 == e.query_f32 &&
           e.status_u32 == n * kOrdinaryCtasPerRow &&
           e.score_f32 == e.status_u32 * kMaxSelected;
}

std::optional<CheckedSpan> checked_span(const BorrowedSpan& s,
                                        std::size_t expected,
                                        std::size_t guard) noexcept {
    if (!s.base || s.payload_bytes != expected || s.payload_offset < guard ||
        s.payload_offset > s.capacity_bytes ||
        s.capacity_bytes > std::numeric_limits<CUdeviceptr>::max() - s.base)
        return std::nullopt;

    const auto remaining = s.capacity_bytes - s.payload_offset;
    if (expected > remaining || guard > remaining - expected)
        return std::nullopt;

    const auto payload = s.base + s.payload_offset;
    if (payload % alignment != 0)
        return std::nullopt;

    // Both guards and the payload are now within the nonwrapping envelope.
    return CheckedSpan{{s.base, s.base + s.capacity_bytes},
                       {payload - guard, payload + expected + guard}, payload};
}
} // namespace

std::optional<PreparedArguments>
prepare_ordinary_arguments(const Extents& e, const BorrowedSpans& spans) noexcept {
    if (!geometry(e))
        return std::nullopt;

    const std::array<std::size_t, roles> sizes{
        e.row_records * sizeof(Row), e.cell_records * sizeof(Cell),
        e.query_f32 * sizeof(float), e.key_cells * kv_cell_bytes,
        e.value_cells * kv_cell_bytes, e.context_f32 * sizeof(float),
        e.score_f32 * sizeof(float), e.status_u32 * sizeof(Status),
    };
    PreparedArguments out{e, {}, e.status_u32, kWarp, 0};
    std::array<CheckedSpan, roles> checked{};
    for (std::size_t i = 0; i < roles; ++i) {
        const auto role = static_cast<Role>(i);
        // Only the resident payload is offered for K/V. Guard provenance and
        // the read lease are the producer's responsibility, not inferred here.
        const auto guard = (role == Role::key || role == Role::value) ? 0 : guard_bytes;
        const auto view = checked_span(spans[i], sizes[i], guard);
        if (!view)
            return std::nullopt;

        for (std::size_t j = 0; j < i; ++j) {
            const auto& previous = checked[j];
            if (view->footprint.overlaps(previous.footprint) ||
                (view->allocation.overlaps(previous.allocation) &&
                 !view->allocation.same_as(previous.allocation)))
                return std::nullopt;
        }
        checked[i] = *view;
        out.payloads[i] = view->payload;
    }
    return out;
}

} // namespace ordinary_qsa::observation_prep
