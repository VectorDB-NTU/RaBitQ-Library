#pragma once

#include <cstddef>
#include <cstdint>

namespace rabitqlib::simd {
// Raw float32 distances accept arbitrary dimensions and unaligned inputs.
float euclidean_sqr(const float* a, const float* b, size_t dim);
float dot_product(const float* a, const float* b, size_t dim);
float dot_product_dis(const float* a, const float* b, size_t dim);
float l2norm_sqr(const float* a, size_t dim);

// The transpose and mask-IP dispatchers are declared in rabitqlib/utils/space.hpp.
void scalar_quantize_uint8(
    uint8_t* result, const float* data, size_t dim, float lo, float delta
);
void scalar_quantize_uint16(
    uint16_t* result, const float* data, size_t dim, float lo, float delta
);

}  // namespace rabitqlib::simd
