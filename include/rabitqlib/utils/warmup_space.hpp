#pragma once

#include <cstddef>
#include <cstdint>

#include "rabitqlib/utils/bitops.hpp"

namespace rabitqlib {

float warmup_ip_x0_q_512(
    const uint8_t* data,
    const uint64_t* query,
    float delta,
    float vl,
    size_t padded_dim,
    size_t b_query
);

float warmup_ip_x0_q_512(
    const uint64_t* data,
    const uint64_t* query,
    float delta,
    float vl,
    size_t padded_dim,
    size_t b_query
);

namespace detail {
// Scalar word-interleaved query planes; distinct from the 512-coordinate layout.
// Compiled in src/utils/warmup_space.cpp.
float ip_x0_q_impl(
    const uint64_t* data,
    const uint64_t* query,
    float delta,
    float vl,
    size_t padded_dim,
    size_t b_query
);
}  // namespace detail

template <uint32_t BQuery>
[[deprecated("unused by RaBitQ-Library and scheduled for removal")]] inline float
warmup_ip_x0_q(
    const uint64_t* data,
    const uint64_t* query,
    float delta,
    float vl,
    size_t padded_dim,
    [[maybe_unused]] size_t unused_query_bits = 0  // not used
) {
    return detail::ip_x0_q_impl(data, query, delta, vl, padded_dim, BQuery);
}

}  // namespace rabitqlib
