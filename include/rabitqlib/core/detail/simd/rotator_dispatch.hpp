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

// FHT/block rotation (RotatorType::FhtBlockRotator). `scratch` holds padded_dim floats and
// must not overlap `rotated_data`; `stride` is the cross-block permutation stride for
// padded_dim.
void fht_block_rotate_generic(
    const float* data,
    float* rotated_data,
    size_t dim,
    size_t padded_dim,
    size_t stride,
    const uint8_t* flip,
    float* scratch
);
void fht_block_rotate_avx2(
    const float* data,
    float* rotated_data,
    size_t dim,
    size_t padded_dim,
    size_t stride,
    const uint8_t* flip,
    float* scratch
);
void fht_block_rotate_avx512(
    const float* data,
    float* rotated_data,
    size_t dim,
    size_t padded_dim,
    size_t stride,
    const uint8_t* flip,
    float* scratch
);
void fht_block_rotate_neon(
    const float* data,
    float* rotated_data,
    size_t dim,
    size_t padded_dim,
    size_t stride,
    const uint8_t* flip,
    float* scratch
);

void flip_sign_generic(const uint8_t* flip, float* data, size_t dim);
void kacs_walk_generic(float* data, size_t len);
void fht_rotate_generic(
    const float* data,
    float* rotated_data,
    size_t dim,
    size_t padded_dim,
    size_t trunc_dim,
    float scale_factor,
    const uint8_t* flip
);

void flip_sign_avx2(const uint8_t* flip, float* data, size_t dim);
void kacs_walk_avx2(float* data, size_t len);
void fht_rotate_avx2(
    const float* data,
    float* rotated_data,
    size_t dim,
    size_t padded_dim,
    size_t trunc_dim,
    float scale_factor,
    const uint8_t* flip
);

void flip_sign_avx512(const uint8_t* flip, float* data, size_t dim);
void kacs_walk_avx512(float* data, size_t len);
void fht_rotate_avx512(
    const float* data,
    float* rotated_data,
    size_t dim,
    size_t padded_dim,
    size_t trunc_dim,
    float scale_factor,
    const uint8_t* flip
);

void flip_sign_neon(const uint8_t* flip, float* data, size_t dim);
void kacs_walk_neon(float* data, size_t len);
void fht_rotate_neon(
    const float* data,
    float* rotated_data,
    size_t dim,
    size_t padded_dim,
    size_t trunc_dim,
    float scale_factor,
    const uint8_t* flip
);

}  // namespace rabitqlib::simd
