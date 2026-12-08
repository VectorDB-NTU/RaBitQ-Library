// The implementation is largely based on the implementation of Faiss.
// https://github.com/facebookresearch/faiss/wiki/Fast-accumulation-of-PQ-and-AQ-codes-(FastScan)

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

#include "rabitqlib/core/detail/unsupported_type.hpp"

namespace rabitqlib::fastscan {

inline constexpr std::array<int, 16> kPos = {
    3 /*0000*/,
    3 /*0001*/,
    2 /*0010*/,
    3 /*0011*/,
    1 /*0100*/,
    3 /*0101*/,
    2 /*0110*/,
    3 /*0111*/,
    0 /*1000*/,
    3 /*1001*/,
    2 /*1010*/,
    3 /*1011*/,
    1 /*1100*/,
    3 /*1101*/,
    2 /*1110*/,
    3 /*1111*/,
};  // kPos[j]: query coordinate of j's lowest set bit (bit 3 is q0, bit 0 is q3)

// Accumulate one batch into int32_t results. Throws if a result exceeds int32_t.
// dim must be a positive multiple of 16.
// Requires AVX2/FMA, AVX-512, or ARM NEON; otherwise throws std::runtime_error.
void accumulate(
    const uint8_t* __restrict__ codes,
    const uint8_t* __restrict__ lookup_table,
    int32_t* __restrict__ accumulated_values,
    size_t dim
);

// Build one 16-entry table of subset sums for each group of 4 query coordinates.
// Requires dim % 4 == 0. Accepts float, which uses runtime SIMD dispatch, and double;
// both are compiled in the library.
template <typename T>
void pack_lut(size_t, const T* __restrict__, T* __restrict__) {
    static_assert(
        rabitqlib::detail::kUnsupportedType<T>, "pack_lut supports only float and double"
    );
}
template <>
void pack_lut<float>(size_t dim, const float* __restrict__ query, float* __restrict__ lut);
template <>
void pack_lut<double>(
    size_t dim, const double* __restrict__ query, double* __restrict__ lut
);
}  // namespace rabitqlib::fastscan
