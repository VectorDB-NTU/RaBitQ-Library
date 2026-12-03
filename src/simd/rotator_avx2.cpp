#include <immintrin.h>

#include <cstdint>
#include <cstring>
#include <limits>

#include "rabitqlib/core/detail/simd/rotator_dispatch.hpp"
#include "rotator_kernels.hpp"

namespace rabitqlib::simd {

void flip_sign_avx2(const uint8_t* flip, float* data, size_t dim) {
    // Process 32 floats (4 AVX2 registers) per iteration; requires dim % 32 == 0.
    constexpr size_t kFloatsPerChunk = 32;

    const __m256i bit_select =
        _mm256_setr_epi32(0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80);
    const __m256 sign_flip =
        _mm256_castsi256_ps(_mm256_set1_epi32(std::numeric_limits<int>::min()));

    // Utility lambda to create a mask for flipping signs
    auto create_mask = [&](uint8_t byte_mask) -> __m256 {
        __m256i mask_bits = _mm256_set1_epi32(byte_mask);
        __m256i test = _mm256_and_si256(mask_bits, bit_select);
        __m256i cmp = _mm256_cmpeq_epi32(test, bit_select);
        return _mm256_and_ps(_mm256_castsi256_ps(cmp), sign_flip);
    };

    for (size_t i = 0; i < dim; i += kFloatsPerChunk) {
        uint32_t mask_bits;
        std::memcpy(&mask_bits, &flip[i / 8], sizeof(mask_bits));

        for (int b = 0; b < 4; ++b) {
            __m256 xor_mask = create_mask((mask_bits >> (b * 8)) & 0xFF);
            __m256 vec = _mm256_loadu_ps(&data[i + b * 8]);
            vec = _mm256_xor_ps(vec, xor_mask);
            _mm256_storeu_ps(&data[i + b * 8], vec);
        }
    }
}

void kacs_walk_avx2(float* data, size_t len) {
    // Requires len % 16 == 0: each half contains whole 8-float registers.
    for (size_t i = 0; i < len / 2; i += 8) {
        __m256 x = _mm256_loadu_ps(&data[i]);
        __m256 y = _mm256_loadu_ps(&data[i + (len / 2)]);

        __m256 new_x = _mm256_add_ps(x, y);
        __m256 new_y = _mm256_sub_ps(x, y);

        _mm256_storeu_ps(&data[i], new_x);
        _mm256_storeu_ps(&data[i + (len / 2)], new_y);
    }
}

void fht_rotate_avx2(
    const float* data,
    float* rotated_data,
    size_t dim,
    size_t padded_dim,
    size_t trunc_dim,
    float scale_factor,
    const uint8_t* flip
) {
    fht_rotate_impl<flip_sign_avx2, kacs_walk_avx2>(
        data, rotated_data, dim, padded_dim, trunc_dim, scale_factor, flip
    );
}

namespace {
// stride_gather with hardware gathers; indices stay below 2 * n, so signed compares work.
void stride_gather_avx2(
    const float* in, float* out, size_t n, size_t stride, const uint8_t* flip
) {
    alignas(32) int32_t first[8];
    for (size_t lane = 0; lane < 8; ++lane) {
        first[lane] = static_cast<int32_t>((lane * stride) % n);
    }
    __m256i index = _mm256_load_si256(reinterpret_cast<const __m256i*>(first));
    const __m256i limit = _mm256_set1_epi32(static_cast<int32_t>(n));
    const __m256i last = _mm256_set1_epi32(static_cast<int32_t>(n - 1));
    const __m256i step = _mm256_set1_epi32(static_cast<int32_t>((8 * stride) % n));
    const __m256i bit_select =
        _mm256_setr_epi32(0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80);
    const __m256i sign = _mm256_set1_epi32(std::numeric_limits<int32_t>::min());
    for (size_t i = 0; i < n; i += 8) {
        const __m256i bits = _mm256_and_si256(_mm256_set1_epi32(flip[i / 8]), bit_select);
        const __m256i flips = _mm256_and_si256(_mm256_cmpeq_epi32(bits, bit_select), sign);
        const __m256 values = _mm256_i32gather_ps(in, index, 4);
        _mm256_storeu_ps(out + i, _mm256_xor_ps(values, _mm256_castsi256_ps(flips)));
        index = _mm256_add_epi32(index, step);
        index = _mm256_sub_epi32(
            index, _mm256_and_si256(_mm256_cmpgt_epi32(index, last), limit)
        );
    }
}
}  // namespace

void fht_block_rotate_avx2(
    const float* data,
    float* rotated_data,
    size_t dim,
    size_t padded_dim,
    size_t stride,
    const uint8_t* flip,
    float* scratch
) {
    fht_block_rotate_impl<flip_sign_avx2, fht_normalized, stride_gather_avx2>(
        data, rotated_data, dim, padded_dim, stride, flip, scratch
    );
}

}  // namespace rabitqlib::simd
