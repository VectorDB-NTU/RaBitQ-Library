#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <vector>

#include "rabitqlib/core/detail/simd/space_dispatch.hpp"
#include "rabitqlib/utils/cpu_features.hpp"
#include "rabitqlib/utils/space.hpp"

namespace rabitqlib {
namespace {
template <typename T>
void check_quantization(void (*quantize)(T*, const float*, size_t, float, float)) {
    const auto check =
        [&](const std::vector<float>& input, size_t dim, float lo, float delta) {
            SCOPED_TRACE(dim);
            SCOPED_TRACE(delta);
            std::vector<T> actual(dim + 2, 99), expected(actual);
            const float reciprocal = 1.0F / delta;
            for (size_t i = 0; i < dim; ++i) {
                expected[i + 1] =
                    static_cast<T>(std::round((input[i + 1] - lo) * reciprocal));
            }
            quantize(actual.data() + 1, input.data() + 1, dim, lo, delta);
            EXPECT_EQ(actual, expected);
        };
    const auto max = static_cast<float>(std::numeric_limits<T>::max());
    for (const auto& params : {std::array<float, 2>{0, 1}, {-3.25F, 0.125F}, {-7, 0.1F}}) {
        const float lo = params[0], delta = params[1];
        std::vector<float> input(1, 0);  // Offset SIMD loads by one float.
        input.push_back(lo);
        input.push_back(lo + max * delta);
        for (size_t code = 0; code < static_cast<size_t>(max); ++code) {
            const float half = lo + (static_cast<float>(code) + 0.5F) * delta;
            input.push_back(std::nextafter(half, -std::numeric_limits<float>::infinity()));
            input.push_back(half);
            input.push_back(std::nextafter(half, std::numeric_limits<float>::infinity()));
        }
        for (size_t dim : std::array<size_t, 14>{
                 0UL,
                 1UL,
                 3UL,
                 4UL,
                 7UL,
                 8UL,
                 9UL,
                 15UL,
                 16UL,
                 17UL,
                 31UL,
                 32UL,
                 33UL,
                 input.size() - 1}) {
            check(input, dim, lo, delta);
        }
    }

    // Keep exact half-integers at the old SIMD/tail regression coordinates.
    const std::array<float, 9> values{
        0.5F,
        1.5F,
        2.5F,
        3.5F,
        4.5F,
        std::nextafter(2.5F, 0.0F),
        std::nextafter(2.5F, std::numeric_limits<float>::infinity()),
        125.5F,
        126.5F,
    };
    std::vector<float> input(34);
    for (size_t i = 0; i < 33; ++i) {
        input[i + 1] = (i == 8 || i == 16 || i == 32) ? 2.5F : values[i % values.size()];
    }
    SCOPED_TRACE("Half-integer lane boundaries");
    check(input, 33, 0.0F, 1.0F);
}

template <typename T>
void check_zero_range(void (*quantize)(T*, const float*, size_t, float, float)) {
    for (float lo : {0.0F, -3.25F, 7.5F}) {
        for (float delta : {0.0F, -0.0F}) {
            for (size_t dim :
                 {0U, 1U, 3U, 4U, 7U, 8U, 9U, 15U, 16U, 17U, 31U, 32U, 33U, 65U, 256U}) {
                SCOPED_TRACE(::testing::Message() << lo << "/" << delta << "/" << dim);
                std::vector<float> input(dim + 2, lo);
                // Offset both buffers to cover unaligned SIMD accesses and tails.
                std::vector<T> actual(dim + 2, 99), expected(dim + 2, 0);
                expected.front() = expected.back() = 99;
                quantize(actual.data() + 1, input.data() + 1, dim, lo, delta);
                EXPECT_EQ(actual, expected);
            }
        }
    }
}

template <typename T>
void check_transpose(
    void (*transpose)(const T*, uint64_t*, size_t, size_t), bool blocked512
) {
    for (size_t dim : {0U,   32U,  64U,  96U,  128U, 160U,  256U,  288U,  448U,  480U, 512U,
                       544U, 576U, 768U, 960U, 992U, 1024U, 1056U, 1088U, 4096U, 4128U}) {
        std::vector<T> input(dim + 1);
        for (size_t i = 0; i < dim; ++i) {
            input[i + 1] =
                static_cast<T>((i * 977 + i / 7) ^ (1U << (i % (sizeof(T) * 8))));
        }
        for (size_t bits = 0; bits <= sizeof(T) * 8; ++bits) {
            SCOPED_TRACE(dim);
            SCOPED_TRACE(bits);
            std::vector<uint64_t> actual((dim + 63) / 64 * bits + 2, UINT64_MAX);
            std::vector<uint64_t> expected(actual.size(), 0);
            expected.front() = expected.back() = UINT64_MAX;
            size_t offset = 1;
            const size_t block_size = blocked512 ? 512 : 64;
            for (size_t block = 0; block < dim; block += block_size) {
                const size_t chunks = (std::min(block_size, dim - block) + 63) / 64;
                for (size_t b = 0; b < bits; ++b) {
                    for (size_t c = 0; c < chunks; ++c) {
                        const size_t width = std::min(size_t{64}, dim - block - c * 64);
                        for (size_t i = 0; i < width; ++i) {
                            expected[offset + b * chunks + c] |=
                                uint64_t{(input[block + c * 64 + i + 1] >> b) & 1U}
                                << (width - 1 - i);
                        }
                    }
                }
                offset += chunks * bits;
            }
            transpose(input.data() + 1, actual.data() + 1, dim, bits);
            EXPECT_EQ(actual, expected);

            // Keep both buffers exact at the end for sanitizer overread/overwrite
            // coverage, while offsetting SIMD accesses by one natural element.
            auto exact_input = std::make_unique<T[]>(dim + 1);
            std::copy(input.begin(), input.end(), exact_input.get());
            auto exact_output = std::make_unique<uint64_t[]>(actual.size() - 1);
            exact_output[0] = UINT64_MAX;
            transpose(exact_input.get() + 1, exact_output.get() + 1, dim, bits);
            EXPECT_EQ(exact_output[0], UINT64_MAX);
            EXPECT_TRUE(
                std::equal(expected.begin() + 1, expected.end() - 1, exact_output.get() + 1)
            );
        }
    }
}
}  // namespace

TEST(QueryPreparationTest, QuantizationMatchesHalfAwayRoundingAndTails) {
    check_quantization(simd::scalar_quantize_uint8_generic);
    check_quantization(simd::scalar_quantize_uint16_generic);
    // Exercise the public templates as well as the kernels they dispatch to.
    check_quantization(scalar_quantize<uint8_t, float>);
    check_quantization(scalar_quantize<uint16_t, float>);
#if defined(__aarch64__) || defined(_M_ARM64)
    if (cpu::has_neon()) {
        check_quantization(simd::scalar_quantize_uint8_neon);
        check_quantization(simd::scalar_quantize_uint16_neon);
    }
#endif
#if defined(__x86_64__) || defined(_M_X64)
    if (cpu::has_avx2()) {
        check_quantization(simd::scalar_quantize_uint8_avx2);
        check_quantization(simd::scalar_quantize_uint16_avx2);
    }
    if (cpu::has_avx512_core()) {
        check_quantization(simd::scalar_quantize_uint8_avx512);
        check_quantization(simd::scalar_quantize_uint16_avx512);
    }
#endif
}

// The non-SIMD quantizer rounds half away from zero, unlike truncation (0, 0, 1, 2, 2)
// or rounding half to even (0, 0, 2, 2, 3).
TEST(QueryPreparationTest, NormalQuantizerRoundsHalfAwayFromZero) {
    const std::array<float, 5> values{0.4F, 0.5F, 1.5F, 2.5F, 2.6F};
    const auto check = [&](auto code) {
        using Code = decltype(code);
        std::array<Code, 5> codes{};
        scalar_impl::scalar_quantize_normal<Code>(
            codes.data(), values.data(), 5, 0.0F, 1.0F
        );
        EXPECT_EQ(codes, (std::array<Code, 5>{0, 1, 2, 3, 3}));
    };
    check(uint8_t{});
    check(uint16_t{});
    check(uint32_t{});
}

TEST(QueryPreparationTest, ZeroRangeQuantizationMatchesAcrossBackendsAndTails) {
    check_zero_range(simd::scalar_quantize_uint8_generic);
    check_zero_range(simd::scalar_quantize_uint16_generic);
    check_zero_range(scalar_quantize<uint8_t, float>);
    check_zero_range(scalar_quantize<uint16_t, float>);
    check_zero_range(scalar_quantize<uint32_t, float>);
    check_zero_range(scalar_impl::scalar_quantize_normal<uint8_t>);
    check_zero_range(scalar_impl::scalar_quantize_normal<uint16_t>);
#if defined(__aarch64__) || defined(_M_ARM64)
    if (cpu::has_neon()) {
        check_zero_range(simd::scalar_quantize_uint8_neon);
        check_zero_range(simd::scalar_quantize_uint16_neon);
    }
#endif
#if defined(__x86_64__) || defined(_M_X64)
    if (cpu::has_avx2()) {
        check_zero_range(simd::scalar_quantize_uint8_avx2);
        check_zero_range(simd::scalar_quantize_uint16_avx2);
    }
    if (cpu::has_avx512_core()) {
        check_zero_range(simd::scalar_quantize_uint8_avx512);
        check_zero_range(simd::scalar_quantize_uint16_avx512);
    }
#endif
}

TEST(QueryPreparationTest, TranspositionMatchesCoordinateReferenceAndBounds) {
    check_transpose(simd::new_transpose_bin_generic, false);
    check_transpose(simd::new_transpose_bin_512_generic, true);
    check_transpose(new_transpose_bin, false);
    check_transpose(new_transpose_bin_512, true);
#if defined(__aarch64__) || defined(_M_ARM64)
    if (cpu::has_neon()) {
        check_transpose(simd::new_transpose_bin_neon, false);
        check_transpose(simd::new_transpose_bin_512_neon, true);
    }
#endif
#if defined(__x86_64__) || defined(_M_X64)
    if (cpu::has_avx2()) {
        check_transpose(simd::new_transpose_bin_avx2, false);
        check_transpose(simd::new_transpose_bin_512_avx2, true);
    }
    if (cpu::has_avx512_core()) {
        check_transpose(simd::new_transpose_bin_avx512, false);
        check_transpose(simd::new_transpose_bin_512_avx512, true);
    }
#endif
}
}  // namespace rabitqlib
