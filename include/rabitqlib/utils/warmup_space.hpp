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

}  // namespace rabitqlib
