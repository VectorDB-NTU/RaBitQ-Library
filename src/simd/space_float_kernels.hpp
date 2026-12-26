#pragma once

#include <immintrin.h>

#include <cstddef>
#include <cstdint>

#include "packed_tail_avx2.hpp"

namespace rabitqlib::simd {
namespace {
#ifdef __AVX512F__
using Vec = __m512;
constexpr size_t kWidth = 16;
inline Vec zero() { return _mm512_setzero_ps(); }
inline Vec load(const float* p) { return _mm512_loadu_ps(p); }
inline Vec load(const uint8_t* p) {
    return _mm512_cvtepi32_ps(
        _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p)))
    );
}
inline Vec add(Vec a, Vec b) { return _mm512_add_ps(a, b); }
inline Vec sub(Vec a, Vec b) { return _mm512_sub_ps(a, b); }
inline Vec fma(Vec a, Vec b, Vec c) { return _mm512_fmadd_ps(a, b, c); }
inline float reduce(Vec a) { return _mm512_reduce_add_ps(a); }
#else
using Vec = __m256;
constexpr size_t kWidth = 8;
inline Vec zero() { return _mm256_setzero_ps(); }
inline Vec load(const float* p) { return _mm256_loadu_ps(p); }
inline Vec load(const uint8_t* p) {
    return _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadu_si64(p)));
}
inline Vec add(Vec a, Vec b) { return _mm256_add_ps(a, b); }
inline Vec sub(Vec a, Vec b) { return _mm256_sub_ps(a, b); }
inline Vec fma(Vec a, Vec b, Vec c) { return _mm256_fmadd_ps(a, b, c); }
inline float reduce(Vec a) { return detail::reduce_add_avx2(a); }
#endif
inline Vec tail_load(const float* p, size_t remaining) {
#ifdef __AVX512F__
    return _mm512_maskz_loadu_ps(static_cast<__mmask16>((1U << remaining) - 1), p);
#else
    __m256i mask = _mm256_cmpgt_epi32(
        _mm256_set1_epi32(static_cast<int>(remaining)),
        _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7)
    );
    return _mm256_maskload_ps(p, mask);
#endif
}
inline Vec tail_load(const uint8_t* p, size_t remaining) {
#ifdef __AVX512F__
    const __m512i bytes =
        _mm512_maskz_loadu_epi8(static_cast<__mmask64>((uint64_t{1} << remaining) - 1), p);
    return _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm512_castsi512_si128(bytes)));
#else
    // Assemble the bytes in a register; a stack copy would block store forwarding.
    uint64_t word = 0;
    for (size_t i = 0; i < remaining; ++i) {
        word |= uint64_t{p[i]} << (8 * i);
    }
    const __m128i bytes = _mm_cvtsi64_si128(static_cast<long long>(word));
    return _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(bytes));
#endif
}
// Four independent accumulation chains avoid a single FMA dependency bottleneck.
// Partial loads preserve the unpadded-input contract. Operand is float or uint8_t;
// uint8_t values convert exactly to float.
enum class FloatOperation { SquaredL2, Dot, InnerProductDistance, SquaredNorm };

template <FloatOperation Op, typename Operand>
inline float raw_float(const float* a, const Operand* b, size_t dim) {
    Vec s0 = zero(), s1 = zero(), s2 = zero(), s3 = zero();
    size_t i = 0;
    auto accumulate = [](Vec sum, Vec x, Vec y) {
        if constexpr (Op == FloatOperation::SquaredL2) {
            Vec d = sub(x, y);
            return fma(d, d, sum);
        } else if constexpr (Op == FloatOperation::SquaredNorm) {
            return fma(x, x, sum);
        } else {
            return fma(x, y, sum);
        }
    };
    auto step = [&](Vec sum, size_t at) {
        Vec x = load(a + at);
        if constexpr (Op == FloatOperation::SquaredNorm) {
            return accumulate(sum, x, x);
        } else {
            return accumulate(sum, x, load(b + at));
        }
    };
    for (; dim - i >= kWidth * 4; i += kWidth * 4) {
        s0 = step(s0, i);
        s1 = step(s1, i + kWidth);
        s2 = step(s2, i + kWidth * 2);
        s3 = step(s3, i + kWidth * 3);
    }
    Vec sum = add(add(s0, s1), add(s2, s3));
    for (; dim - i >= kWidth; i += kWidth) {
        sum = step(sum, i);
    }
    if (i < dim) {
        Vec x = tail_load(a + i, dim - i);
        if constexpr (Op == FloatOperation::SquaredNorm) {
            sum = accumulate(sum, x, x);
        } else {
            sum = accumulate(sum, x, tail_load(b + i, dim - i));
        }
    }
    float result = reduce(sum);
    if constexpr (Op == FloatOperation::InnerProductDistance) {
        return 1.0F - result;
    }
    return result;
}
}  // namespace
}  // namespace rabitqlib::simd
