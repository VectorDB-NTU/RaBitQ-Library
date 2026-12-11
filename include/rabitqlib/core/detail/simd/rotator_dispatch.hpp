#pragma once

#include <cstddef>
#include <cstdint>

namespace rabitqlib::simd {

void flip_sign(const uint8_t* flip, float* data, size_t dim);

void kacs_walk(float* data, size_t len);

void fht_rotate(
    const float* data,
    float* rotated_data,
    size_t dim,
    size_t padded_dim,
    size_t trunc_dim,
    float scale_factor,
    const uint8_t* flip
);

// Rotates with the FHT/block construction; scratch storage is thread-local.
void fht_block_rotate(
    const float* data,
    float* rotated_data,
    size_t dim,
    size_t padded_dim,
    size_t stride,
    const uint8_t* flip
);

}  // namespace rabitqlib::simd
