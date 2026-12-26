#include <immintrin.h>

#include <cstdint>
#include <cstring>

#include "packed_tail_avx2.hpp"
#include "rabitqlib/utils/bitops.hpp"
#include "space_backends.hpp"

namespace rabitqlib::simd::excode_ipimpl {

namespace {
// Accumulate the two halves independently to shorten the FMA dependency chain.
inline void contribute_ip(
    __m128i vec, const float* __restrict__ query, __m256& sum, __m256& sum_hi
) {
    __m256 q = _mm256_loadu_ps(query);
    __m256 cf = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(vec));
    sum = _mm256_fmadd_ps(q, cf, sum);

    q = _mm256_loadu_ps(query + 8);
    cf = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(vec, 8)));
    sum_hi = _mm256_fmadd_ps(q, cf, sum_hi);
}

inline void contribute_ip_signed(
    __m128i vec, const float* __restrict__ query, __m256& sum, __m256& sum_hi
) {
    __m256 q = _mm256_loadu_ps(query);
    __m256 cf = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(vec));
    sum = _mm256_fmadd_ps(cf, q, sum);

    q = _mm256_loadu_ps(query + 8);
    cf = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(vec, 8)));
    sum_hi = _mm256_fmadd_ps(cf, q, sum_hi);
}
}  // namespace

// ip16_fxu1 consumes groups of 16 float query values and packed 1-bit codes.
// This translation unit uses AVX2/FMA; callers should use runtime dispatch.
// Packed extra-bit layouts are owned by core/pack_excode.hpp.

float ip16_fxu1_avx2(
    const float* __restrict__ query, const uint8_t* __restrict__ compact_code, size_t dim
) {
    __m256 sum0 = _mm256_setzero_ps(), sum1 = sum0, sum2 = sum0, sum3 = sum0;

    const __m256i bitmask = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
    const auto accumulate_byte = [&](__m256 sum, const float* q_ptr, uint8_t byte) {
        const __m256 q = _mm256_loadu_ps(q_ptr);
        const __m256i byte_v = _mm256_set1_epi32(byte);
        const __m256i isolated = _mm256_and_si256(byte_v, bitmask);
        const __m256i mask = _mm256_cmpeq_epi32(isolated, bitmask);
        return _mm256_add_ps(sum, _mm256_and_ps(q, _mm256_castsi256_ps(mask)));
    };

    size_t i = 0;
    for (; i + 32 <= dim; i += 32) {
        sum0 = accumulate_byte(sum0, query + i, compact_code[0]);
        sum1 = accumulate_byte(sum1, query + i + 8, compact_code[1]);
        sum2 = accumulate_byte(sum2, query + i + 16, compact_code[2]);
        sum3 = accumulate_byte(sum3, query + i + 24, compact_code[3]);
        compact_code += 4;
    }
    for (; i < dim; i += 8) {
        sum0 = accumulate_byte(sum0, query + i, *compact_code);
        ++compact_code;
    }
    return detail::reduce_add_avx2(
        _mm256_add_ps(_mm256_add_ps(sum0, sum1), _mm256_add_ps(sum2, sum3))
    );
}

float ip64_fxu2_avx2(
    const float* __restrict__ query, const uint8_t* __restrict__ compact_code, size_t dim
) {
    __m256 sum0 = _mm256_setzero_ps(), sum1 = sum0, sum2 = sum0, sum3 = sum0;

    float result = 0;
    const __m128i mask = _mm_set1_epi8(0b00000011);

    for (size_t i = 0; i < dim - dim % 64; i += 64) {
        __m128i compact = _mm_loadu_si128(reinterpret_cast<const __m128i*>(compact_code));

        __m128i vec_00_to_15 = _mm_and_si128(compact, mask);
        __m128i vec_16_to_31 = _mm_and_si128(_mm_srli_epi16(compact, 2), mask);
        __m128i vec_32_to_47 = _mm_and_si128(_mm_srli_epi16(compact, 4), mask);
        __m128i vec_48_to_63 = _mm_and_si128(_mm_srli_epi16(compact, 6), mask);
        contribute_ip(vec_00_to_15, &query[i], sum0, sum1);
        contribute_ip(vec_16_to_31, &query[i + 16], sum2, sum3);
        contribute_ip(vec_32_to_47, &query[i + 32], sum0, sum1);
        contribute_ip(vec_48_to_63, &query[i + 48], sum2, sum3);

        compact_code += 16;
    }

    detail::accumulate_excode_tail_avx2<2>(
        query + dim - dim % 64, compact_code, dim % 64, sum0, sum1
    );
    result = detail::reduce_add_avx2(
        _mm256_add_ps(_mm256_add_ps(sum0, sum1), _mm256_add_ps(sum2, sum3))
    );

    return result;
}

float ip64_fxu3_avx2(
    const float* __restrict__ query, const uint8_t* __restrict__ compact_code, size_t dim
) {
    __m256 sum0 = _mm256_setzero_ps(), sum1 = sum0, sum2 = sum0, sum3 = sum0;

    float result = 0;
    const __m128i mask = _mm_set1_epi8(0b11);
    const __m128i top_mask = _mm_set1_epi8(0b100);

    for (size_t i = 0; i < dim - dim % 64; i += 64) {
        __m128i compact2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(compact_code));
        compact_code += 16;

        const uint64_t top_bit = bitops::load_word(compact_code, sizeof(uint64_t));
        compact_code += 8;

        __m128i vec_00_to_15 = _mm_and_si128(compact2, mask);
        __m128i vec_16_to_31 = _mm_and_si128(_mm_srli_epi16(compact2, 2), mask);
        __m128i vec_32_to_47 = _mm_and_si128(_mm_srli_epi16(compact2, 4), mask);
        __m128i vec_48_to_63 = _mm_and_si128(_mm_srli_epi16(compact2, 6), mask);

        __m128i top_00_to_15 =
            _mm_and_si128(detail::set_u64x(top_bit << 1, top_bit << 2), top_mask);
        __m128i top_16_to_31 =
            _mm_and_si128(detail::set_u64x(top_bit >> 1, top_bit >> 0), top_mask);
        __m128i top_32_to_47 =
            _mm_and_si128(detail::set_u64x(top_bit >> 3, top_bit >> 2), top_mask);
        __m128i top_48_to_63 =
            _mm_and_si128(detail::set_u64x(top_bit >> 5, top_bit >> 4), top_mask);

        vec_00_to_15 = _mm_or_si128(top_00_to_15, vec_00_to_15);
        vec_16_to_31 = _mm_or_si128(top_16_to_31, vec_16_to_31);
        vec_32_to_47 = _mm_or_si128(top_32_to_47, vec_32_to_47);
        vec_48_to_63 = _mm_or_si128(top_48_to_63, vec_48_to_63);
        contribute_ip(vec_00_to_15, &query[i], sum0, sum1);
        contribute_ip(vec_16_to_31, &query[i + 16], sum2, sum3);
        contribute_ip(vec_32_to_47, &query[i + 32], sum0, sum1);
        contribute_ip(vec_48_to_63, &query[i + 48], sum2, sum3);
    }

    detail::accumulate_excode_tail_avx2<3>(
        query + dim - dim % 64, compact_code, dim % 64, sum0, sum1
    );
    result = detail::reduce_add_avx2(
        _mm256_add_ps(_mm256_add_ps(sum0, sum1), _mm256_add_ps(sum2, sum3))
    );

    return result;
}

float ip16_fxu4_avx2(
    const float* __restrict__ query, const uint8_t* __restrict__ compact_code, size_t dim
) {
    __m256 sum0 = _mm256_setzero_ps(), sum1 = sum0, sum2 = sum0, sum3 = sum0;
    const __m128i mask = _mm_set1_epi8(0x0f);

    size_t i = 0;
    for (; i + 32 <= dim; i += 32) {
        const __m128i compact =
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(compact_code));
        const __m128i lo = _mm_and_si128(compact, mask);
        const __m128i hi = _mm_and_si128(_mm_srli_epi16(compact, 4), mask);
        contribute_ip_signed(_mm_unpacklo_epi64(lo, hi), &query[i], sum0, sum1);
        contribute_ip_signed(_mm_unpackhi_epi64(lo, hi), &query[i + 16], sum2, sum3);
        compact_code += 16;
    }
    for (; i < dim; i += 16) {
        const __m128i compact =
            _mm_loadl_epi64(reinterpret_cast<const __m128i*>(compact_code));
        const __m128i lo = _mm_and_si128(compact, mask);
        const __m128i hi = _mm_and_si128(_mm_srli_epi16(compact, 4), mask);
        contribute_ip_signed(_mm_unpacklo_epi64(lo, hi), &query[i], sum0, sum1);
        compact_code += 8;
    }
    return detail::reduce_add_avx2(
        _mm256_add_ps(_mm256_add_ps(sum0, sum1), _mm256_add_ps(sum2, sum3))
    );
}

float ip64_fxu5_avx2(
    const float* __restrict__ query, const uint8_t* __restrict__ compact_code, size_t dim
) {
    __m256 sum0 = _mm256_setzero_ps(), sum1 = sum0, sum2 = sum0, sum3 = sum0;

    float result = 0.0F;
    const __m128i mask = _mm_set1_epi8(0b1111);
    const __m128i top_mask = _mm_set1_epi8(0b10000);

    for (size_t i = 0; i < dim - dim % 64; i += 64) {
        __m128i compact4_1 =
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(compact_code));
        __m128i compact4_2 =
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(compact_code + 16));
        compact_code += 32;

        const uint64_t top_bit = bitops::load_word(compact_code, sizeof(uint64_t));
        compact_code += 8;

        __m128i vec_00_to_15 = _mm_and_si128(compact4_1, mask);
        __m128i vec_16_to_31 = _mm_and_si128(_mm_srli_epi16(compact4_1, 4), mask);
        __m128i vec_32_to_47 = _mm_and_si128(compact4_2, mask);
        __m128i vec_48_to_63 = _mm_and_si128(_mm_srli_epi16(compact4_2, 4), mask);

        __m128i top_00_to_15 =
            _mm_and_si128(detail::set_u64x(top_bit << 3, top_bit << 4), top_mask);
        __m128i top_16_to_31 =
            _mm_and_si128(detail::set_u64x(top_bit << 1, top_bit << 2), top_mask);
        __m128i top_32_to_47 =
            _mm_and_si128(detail::set_u64x(top_bit >> 1, top_bit >> 0), top_mask);
        __m128i top_48_to_63 =
            _mm_and_si128(detail::set_u64x(top_bit >> 3, top_bit >> 2), top_mask);

        vec_00_to_15 = _mm_or_si128(top_00_to_15, vec_00_to_15);
        vec_16_to_31 = _mm_or_si128(top_16_to_31, vec_16_to_31);
        vec_32_to_47 = _mm_or_si128(top_32_to_47, vec_32_to_47);
        vec_48_to_63 = _mm_or_si128(top_48_to_63, vec_48_to_63);

        contribute_ip(vec_00_to_15, &query[i], sum0, sum1);
        contribute_ip(vec_16_to_31, &query[i + 16], sum2, sum3);
        contribute_ip(vec_32_to_47, &query[i + 32], sum0, sum1);
        contribute_ip(vec_48_to_63, &query[i + 48], sum2, sum3);
    }
    detail::accumulate_excode_tail_avx2<5>(
        query + dim - dim % 64, compact_code, dim % 64, sum0, sum1
    );
    result = detail::reduce_add_avx2(
        _mm256_add_ps(_mm256_add_ps(sum0, sum1), _mm256_add_ps(sum2, sum3))
    );

    return result;
}

float ip64_fxu6_avx2(
    const float* __restrict__ query, const uint8_t* __restrict__ compact_code, size_t dim
) {
    __m256 sum0 = _mm256_setzero_ps(), sum1 = sum0, sum2 = sum0, sum3 = sum0;

    float result = 0.0F;
    const __m128i mask6 = _mm_set1_epi8(0b00111111);
    const __m128i mask2 = _mm_set1_epi8(static_cast<char>(0b11000000));

    for (size_t i = 0; i < dim - dim % 64; i += 64) {
        __m128i cpt1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(compact_code));
        __m128i cpt2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(compact_code + 16));
        __m128i cpt3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(compact_code + 32));

        compact_code += 48;

        __m128i vec_00_to_15 = _mm_and_si128(cpt1, mask6);
        __m128i vec_16_to_31 = _mm_and_si128(cpt2, mask6);
        __m128i vec_32_to_47 = _mm_and_si128(cpt3, mask6);
        __m128i vec_48_to_63 = _mm_or_si128(
            _mm_or_si128(
                _mm_srli_epi16(_mm_and_si128(cpt1, mask2), 6),
                _mm_srli_epi16(_mm_and_si128(cpt2, mask2), 4)
            ),
            _mm_srli_epi16(_mm_and_si128(cpt3, mask2), 2)
        );

        contribute_ip(vec_00_to_15, &query[i], sum0, sum1);
        contribute_ip(vec_16_to_31, &query[i + 16], sum2, sum3);
        contribute_ip(vec_32_to_47, &query[i + 32], sum0, sum1);
        contribute_ip(vec_48_to_63, &query[i + 48], sum2, sum3);
    }
    detail::accumulate_excode_tail_avx2<6>(
        query + dim - dim % 64, compact_code, dim % 64, sum0, sum1
    );
    result = detail::reduce_add_avx2(
        _mm256_add_ps(_mm256_add_ps(sum0, sum1), _mm256_add_ps(sum2, sum3))
    );

    return result;
}

float ip64_fxu7_avx2(
    const float* __restrict__ query, const uint8_t* __restrict__ compact_code, size_t dim
) {
    __m256 sum0 = _mm256_setzero_ps(), sum1 = sum0, sum2 = sum0, sum3 = sum0;

    float result = 0.0F;
    const __m128i mask6 = _mm_set1_epi8(0b00111111);
    const __m128i mask2 = _mm_set1_epi8(static_cast<char>(0b11000000));
    const __m128i top_mask = _mm_set1_epi8(0b1000000);

    for (size_t i = 0; i < dim - dim % 64; i += 64) {
        __m128i cpt1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(compact_code));
        __m128i cpt2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(compact_code + 16));
        __m128i cpt3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(compact_code + 32));
        compact_code += 48;

        __m128i vec_00_to_15 = _mm_and_si128(cpt1, mask6);
        __m128i vec_16_to_31 = _mm_and_si128(cpt2, mask6);
        __m128i vec_32_to_47 = _mm_and_si128(cpt3, mask6);
        __m128i vec_48_to_63 = _mm_or_si128(
            _mm_or_si128(
                _mm_srli_epi16(_mm_and_si128(cpt1, mask2), 6),
                _mm_srli_epi16(_mm_and_si128(cpt2, mask2), 4)
            ),
            _mm_srli_epi16(_mm_and_si128(cpt3, mask2), 2)
        );

        const uint64_t top_bit = bitops::load_word(compact_code, sizeof(uint64_t));
        compact_code += 8;

        __m128i top_00_to_15 =
            _mm_and_si128(detail::set_u64x(top_bit << 5, top_bit << 6), top_mask);
        __m128i top_16_to_31 =
            _mm_and_si128(detail::set_u64x(top_bit << 3, top_bit << 4), top_mask);
        __m128i top_32_to_47 =
            _mm_and_si128(detail::set_u64x(top_bit << 1, top_bit << 2), top_mask);
        __m128i top_48_to_63 =
            _mm_and_si128(detail::set_u64x(top_bit >> 1, top_bit << 0), top_mask);

        vec_00_to_15 = _mm_or_si128(top_00_to_15, vec_00_to_15);
        vec_16_to_31 = _mm_or_si128(top_16_to_31, vec_16_to_31);
        vec_32_to_47 = _mm_or_si128(top_32_to_47, vec_32_to_47);
        vec_48_to_63 = _mm_or_si128(top_48_to_63, vec_48_to_63);

        contribute_ip(vec_00_to_15, &query[i], sum0, sum1);
        contribute_ip(vec_16_to_31, &query[i + 16], sum2, sum3);
        contribute_ip(vec_32_to_47, &query[i + 32], sum0, sum1);
        contribute_ip(vec_48_to_63, &query[i + 48], sum2, sum3);
    }

    detail::accumulate_excode_tail_avx2<7>(
        query + dim - dim % 64, compact_code, dim % 64, sum0, sum1
    );
    result = detail::reduce_add_avx2(
        _mm256_add_ps(_mm256_add_ps(sum0, sum1), _mm256_add_ps(sum2, sum3))
    );

    return result;
}

float ip16_fxu8_avx2(
    const float* __restrict__ query, const uint8_t* __restrict__ compact_code, size_t dim
) {
    __m256 sum0 = _mm256_setzero_ps(), sum1 = sum0, sum2 = sum0, sum3 = sum0;
    size_t i = 0;
    for (; i + 32 <= dim; i += 32) {
        const __m128i c0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(compact_code));
        const __m128i c1 =
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(compact_code + 16));
        contribute_ip(c0, &query[i], sum0, sum1);
        contribute_ip(c1, &query[i + 16], sum2, sum3);
        compact_code += 32;
    }
    for (; i < dim; i += 16) {
        const __m128i c8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(compact_code));
        contribute_ip(c8, &query[i], sum0, sum1);
        compact_code += 16;
    }
    return detail::reduce_add_avx2(
        _mm256_add_ps(_mm256_add_ps(sum0, sum1), _mm256_add_ps(sum2, sum3))
    );
}

}  // namespace rabitqlib::simd::excode_ipimpl
