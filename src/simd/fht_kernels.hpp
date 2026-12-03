// AVX intrinsics FHT for RaBitQ rotation, inspired by FFHT:
// https://github.com/FALCONN-LIB/FFHT

#pragma once

#include <immintrin.h>

#include <cstddef>

namespace rabitqlib::simd {
namespace {

// Each stage forms [a+b, a-b] by swapping the paired lanes, negating the
// original upper lane, and adding. XOR changes only the sign bit, replacing
// the duplicated-lane permutations, subtraction from zero, and blends.
// The masks negate odd lanes, upper lane pairs, then the upper 128-bit half.
template <int Stage>
inline __m256 fht_lane_stage(__m256 x) {
    if constexpr (Stage == 0) {
        const __m256 sign =
            _mm256_setr_ps(0.0F, -0.0F, 0.0F, -0.0F, 0.0F, -0.0F, 0.0F, -0.0F);
        return _mm256_add_ps(_mm256_permute_ps(x, 0xB1), _mm256_xor_ps(x, sign));
    } else if constexpr (Stage == 1) {
        const __m256 sign =
            _mm256_setr_ps(0.0F, 0.0F, -0.0F, -0.0F, 0.0F, 0.0F, -0.0F, -0.0F);
        return _mm256_add_ps(_mm256_permute_ps(x, 0x4E), _mm256_xor_ps(x, sign));
    } else {
        const __m256 sign =
            _mm256_setr_ps(0.0F, 0.0F, 0.0F, 0.0F, -0.0F, -0.0F, -0.0F, -0.0F);
        return _mm256_add_ps(_mm256_permute2f128_ps(x, x, 0x01), _mm256_xor_ps(x, sign));
    }
}

inline void fht_butterfly(__m256& a, __m256& b) {
    const __m256 sum = _mm256_add_ps(a, b);
    b = _mm256_sub_ps(a, b);
    a = sum;
}

// Fuse three stages so eight registers are loaded and stored only once.
// Stride is eight for the 64-point leaf, or N/8 for a larger transform.
template <bool Leaf, bool Normalize = false>
inline void fht_eight_registers(float* data, size_t stride, float factor = 1.0F) {
    __m256 a = _mm256_loadu_ps(data);
    __m256 b = _mm256_loadu_ps(data + stride);
    __m256 c = _mm256_loadu_ps(data + 2 * stride);
    __m256 d = _mm256_loadu_ps(data + 3 * stride);
    __m256 e = _mm256_loadu_ps(data + 4 * stride);
    __m256 f = _mm256_loadu_ps(data + 5 * stride);
    __m256 g = _mm256_loadu_ps(data + 6 * stride);
    __m256 h = _mm256_loadu_ps(data + 7 * stride);
    if constexpr (Leaf) {
        // As in FFHT's assembly, finish each stage across all eight registers
        // before starting the next, exposing independent work to the scheduler.
        a = fht_lane_stage<0>(a);
        b = fht_lane_stage<0>(b);
        c = fht_lane_stage<0>(c);
        d = fht_lane_stage<0>(d);
        e = fht_lane_stage<0>(e);
        f = fht_lane_stage<0>(f);
        g = fht_lane_stage<0>(g);
        h = fht_lane_stage<0>(h);
        a = fht_lane_stage<1>(a);
        b = fht_lane_stage<1>(b);
        c = fht_lane_stage<1>(c);
        d = fht_lane_stage<1>(d);
        e = fht_lane_stage<1>(e);
        f = fht_lane_stage<1>(f);
        g = fht_lane_stage<1>(g);
        h = fht_lane_stage<1>(h);
        a = fht_lane_stage<2>(a);
        b = fht_lane_stage<2>(b);
        c = fht_lane_stage<2>(c);
        d = fht_lane_stage<2>(d);
        e = fht_lane_stage<2>(e);
        f = fht_lane_stage<2>(f);
        g = fht_lane_stage<2>(g);
        h = fht_lane_stage<2>(h);
    }
    fht_butterfly(a, b);
    fht_butterfly(c, d);
    fht_butterfly(e, f);
    fht_butterfly(g, h);
    fht_butterfly(a, c);
    fht_butterfly(b, d);
    fht_butterfly(e, g);
    fht_butterfly(f, h);
    fht_butterfly(a, e);
    fht_butterfly(b, f);
    fht_butterfly(c, g);
    fht_butterfly(d, h);
    if constexpr (Normalize) {
        const __m256 multiplier = _mm256_set1_ps(factor);
        a = _mm256_mul_ps(a, multiplier);
        b = _mm256_mul_ps(b, multiplier);
        c = _mm256_mul_ps(c, multiplier);
        d = _mm256_mul_ps(d, multiplier);
        e = _mm256_mul_ps(e, multiplier);
        f = _mm256_mul_ps(f, multiplier);
        g = _mm256_mul_ps(g, multiplier);
        h = _mm256_mul_ps(h, multiplier);
    }
    _mm256_storeu_ps(data, a);
    _mm256_storeu_ps(data + stride, b);
    _mm256_storeu_ps(data + 2 * stride, c);
    _mm256_storeu_ps(data + 3 * stride, d);
    _mm256_storeu_ps(data + 4 * stride, e);
    _mm256_storeu_ps(data + 5 * stride, f);
    _mm256_storeu_ps(data + 6 * stride, g);
    _mm256_storeu_ps(data + 7 * stride, h);
}

// The 32-point transform used by FHT/block rotation: three in-register stages,
// then the stride-8 and stride-16 butterflies across four registers.
template <bool Normalize>
inline void fht_four_registers(float* data, float factor) {
    __m256 a = fht_lane_stage<0>(_mm256_loadu_ps(data));
    __m256 b = fht_lane_stage<0>(_mm256_loadu_ps(data + 8));
    __m256 c = fht_lane_stage<0>(_mm256_loadu_ps(data + 16));
    __m256 d = fht_lane_stage<0>(_mm256_loadu_ps(data + 24));
    a = fht_lane_stage<1>(a);
    b = fht_lane_stage<1>(b);
    c = fht_lane_stage<1>(c);
    d = fht_lane_stage<1>(d);
    a = fht_lane_stage<2>(a);
    b = fht_lane_stage<2>(b);
    c = fht_lane_stage<2>(c);
    d = fht_lane_stage<2>(d);
    fht_butterfly(a, b);
    fht_butterfly(c, d);
    fht_butterfly(a, c);
    fht_butterfly(b, d);
    if constexpr (Normalize) {
        const __m256 multiplier = _mm256_set1_ps(factor);
        a = _mm256_mul_ps(a, multiplier);
        b = _mm256_mul_ps(b, multiplier);
        c = _mm256_mul_ps(c, multiplier);
        d = _mm256_mul_ps(d, multiplier);
    }
    _mm256_storeu_ps(data, a);
    _mm256_storeu_ps(data + 8, b);
    _mm256_storeu_ps(data + 16, c);
    _mm256_storeu_ps(data + 24, d);
}

// Only the outermost merge applies the rotation scale, after every butterfly.
template <size_t LogDim, bool Normalize = false>
void fht_impl(float* data, float factor = 1.0F) {
    static_assert(LogDim >= 5 && LogDim <= 16);
    constexpr size_t kDim = size_t{1} << LogDim;
    if constexpr (LogDim == 5) {
        fht_four_registers<Normalize>(data, factor);
    } else if constexpr (LogDim == 6) {
        fht_eight_registers<true, Normalize>(data, 8, factor);
    } else if constexpr (LogDim < 9) {
        fht_impl<LogDim - 1>(data);
        fht_impl<LogDim - 1>(data + kDim / 2);
        for (size_t i = 0; i < kDim / 2; i += 8) {
            __m256 a = _mm256_loadu_ps(data + i);
            __m256 b = _mm256_loadu_ps(data + kDim / 2 + i);
            fht_butterfly(a, b);
            if constexpr (Normalize) {
                const __m256 multiplier = _mm256_set1_ps(factor);
                a = _mm256_mul_ps(a, multiplier);
                b = _mm256_mul_ps(b, multiplier);
            }
            _mm256_storeu_ps(data + i, a);
            _mm256_storeu_ps(data + kDim / 2 + i, b);
        }
    } else {
        // Recurse into contiguous blocks before merging, keeping the working
        // set cache-local even for the largest supported rotation.
        constexpr size_t kStride = kDim / 8;
        for (size_t block = 0; block < kDim; block += kStride) {
            fht_impl<LogDim - 3>(data + block);
        }
        for (size_t i = 0; i < kStride; i += 8) {
            fht_eight_registers<false, Normalize>(data + i, kStride, factor);
        }
    }
}

}  // namespace
}  // namespace rabitqlib::simd
