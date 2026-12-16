#include "rabitqlib/utils/space.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "rabitqlib/utils/cpu_features.hpp"
#include "rabitqlib/utils/warmup_space.hpp"
#include "space_backends.hpp"
#include "warmup_dispatch.hpp"

using namespace rabitqlib;

TEST(SpaceHelpersTest, CentroidSupportsRequestedWorkerCounts) {
    const std::array<float, 12> data{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    for (size_t workers : {0U, 1U, 2U, 64U}) {
        const auto centroid = compute_centroid(data.data(), 4, 3, workers);
        ASSERT_EQ(centroid.size(), 3U);
        EXPECT_FLOAT_EQ(centroid[0], 5.5F);
        EXPECT_FLOAT_EQ(centroid[1], 6.5F);
        EXPECT_FLOAT_EQ(centroid[2], 7.5F);
    }
}

TEST(SpaceHelpersTest, CentroidIsBitwiseIndependentOfWorkerCount) {
    constexpr size_t kCount = 5000;
    // Three blocks of coordinates, the last one partial, so several workers run.
    constexpr size_t kDim = 37;
    std::vector<float> data(kCount * kDim);
    for (size_t i = 0; i < data.size(); ++i) {
        data[i] = static_cast<float>((i * 2654435761U) % 1000003) * 1e-3F;
    }
    // Each coordinate is the float sum in point order, times 1 / count.
    std::vector<float> expected(kDim, 0.0F);
    for (size_t i = 0; i < kCount; ++i) {
        for (size_t k = 0; k < kDim; ++k) {
            expected[k] += data[i * kDim + k];
        }
    }
    for (float& value : expected) {
        value *= 1.0F / static_cast<float>(kCount);
    }
    const auto serial = compute_centroid(data.data(), kCount, kDim, 1);
    ASSERT_EQ(serial, expected);
    for (size_t workers : {2U, 3U, 8U}) {
        const auto parallel = compute_centroid(data.data(), kCount, kDim, workers);
        EXPECT_EQ(std::memcmp(parallel.data(), serial.data(), kDim * sizeof(float)), 0)
            << workers;
    }
}

TEST(PackBinaryTest, SupportsUnalignedOutput) {
    constexpr size_t kDim = 128;
    std::array<int, kDim> binary_code{};
    for (size_t i = 0; i < kDim; ++i) {
        binary_code[i] = (i % 3) == 0;
    }

    alignas(uint64_t) std::array<uint8_t, (2 * sizeof(uint64_t)) + 1> storage{};
    auto* output = storage.data() + 1;
    ASSERT_NE(reinterpret_cast<uintptr_t>(output) % alignof(uint64_t), 0U);
    pack_binary_to_bytes<uint64_t>(binary_code.data(), output, kDim);

    std::array<uint64_t, 2> packed{};
    std::memcpy(packed.data(), storage.data() + 1, sizeof(packed));
    for (size_t i = 0; i < kDim; ++i) {
        const size_t word = i / 64;
        const auto bit = static_cast<int>((packed[word] >> (63 - (i % 64))) & 1U);
        EXPECT_EQ(bit, binary_code[i]) << "bit " << i;
    }
}

TEST(PackBinaryTest, AllWordSizesPreserveFullAndPartialWordLayout) {
    const auto check = [](auto word_type) {
        using Word = decltype(word_type);
        constexpr size_t kWordBits = sizeof(Word) * 8;
        for (size_t dim : {8U, 16U, 24U, 32U, 48U, 64U, 80U, 96U, 112U, 128U}) {
            SCOPED_TRACE(kWordBits);
            SCOPED_TRACE(dim);
            std::vector<int> signs(dim);
            // All zeros, all ones, and each isolated bit catch order and tail errors.
            for (size_t pattern = 0; pattern < dim + 2; ++pattern) {
                for (size_t i = 0; i < dim; ++i) {
                    signs[i] = pattern == dim + 1 || i == pattern;
                }
                std::vector<uint8_t> output(dim / 8 + 2, 0xA5);
                pack_binary_to_bytes<Word>(signs.data(), output.data() + 1, dim);
                EXPECT_EQ(output.front(), 0xA5);
                EXPECT_EQ(output.back(), 0xA5);
                for (size_t start = 0; start < dim; start += kWordBits) {
                    const size_t width = std::min(kWordBits, dim - start);
                    Word actual = 0;
                    std::memcpy(&actual, output.data() + 1 + start / 8, width / 8);
                    for (size_t bit = 0; bit < width; ++bit) {
                        EXPECT_EQ((actual >> (width - 1 - bit)) & 1U, signs[start + bit]);
                    }
                }
            }
        }
    };
    check(uint8_t{});
    check(uint16_t{});
    check(uint32_t{});
    check(uint64_t{});
}

TEST(MaskIpX0QTest, SupportsUnalignedCodes) {
    constexpr size_t kDim = 128;
    std::array<int, kDim> binary_code{};
    std::array<float, kDim> query{};
    float expected = 0;
    for (size_t i = 0; i < kDim; ++i) {
        binary_code[i] = (i % 3) == 0;
        query[i] = static_cast<float>(i + 1);
        expected += binary_code[i] != 0 ? query[i] : 0;
    }

    alignas(uint64_t) std::array<uint8_t, (2 * sizeof(uint64_t)) + 1> storage{};
    auto* codes = storage.data() + 1;
    ASSERT_NE(reinterpret_cast<uintptr_t>(codes) % alignof(uint64_t), 0U);
    pack_binary_to_bytes<uint64_t>(binary_code.data(), codes, kDim);

#if defined(__x86_64__) || defined(_M_X64)
    if (cpu::has_avx2()) {
        EXPECT_FLOAT_EQ(simd::mask_ip_x0_q_avx2(query.data(), codes, kDim), expected);
    }
#endif
#if defined(__x86_64__) || defined(_M_X64)
    if (cpu::has_avx512_core()) {
        EXPECT_FLOAT_EQ(simd::mask_ip_x0_q_avx512(query.data(), codes, kDim), expected);
    }
#endif
    EXPECT_FLOAT_EQ(mask_ip_x0_q(query.data(), codes, kDim), expected);
}

TEST(WarmupIpX0QTest, SupportsUnalignedCodes) {
    constexpr float kDelta = 0.5F;
    constexpr float kVl = -0.25F;
    for (size_t dim :
         {0UL,
          64UL,
          96UL,
          128UL,
          160UL,
          192UL,
          224UL,
          256UL,
          288UL,
          448UL,
          512UL,
          544UL,
          576UL}) {
        SCOPED_TRACE(dim);
        std::vector<int> data_bits(dim);
        size_t data_popcount = 0;
        for (size_t i = 0; i < dim; ++i) {
            data_bits[i] = (i % 3) == 0;
            data_popcount += data_bits[i] != 0;
        }

        std::vector<uint8_t> storage((dim / 8) + 1);
        auto* codes = storage.data() + 1;
        ASSERT_NE(reinterpret_cast<uintptr_t>(codes) % alignof(uint64_t), 0U);
        pack_binary_to_bytes<uint64_t>(data_bits.data(), codes, dim);

        for (size_t b_query = 0; b_query <= 8; ++b_query) {
            SCOPED_TRACE(b_query);
            std::vector<uint8_t> query_values(dim);
            size_t weighted_intersection = 0;
            for (size_t i = 0; i < dim; ++i) {
                query_values[i] =
                    static_cast<uint8_t>((i * 37 + 11) & ((1U << b_query) - 1));
                if (data_bits[i] != 0) {
                    weighted_intersection += query_values[i];
                }
            }

            std::vector<uint64_t> query(((dim + 63) / 64) * b_query, 0);
            size_t query_offset = 0;
            for (size_t block = 0; block < dim; block += 512) {
                const size_t block_dim = (dim - block < 512) ? dim - block : 512;
                const size_t chunks = (block_dim + 63) / 64;
                for (size_t bit = 0; bit < b_query; ++bit) {
                    for (size_t chunk = 0; chunk < chunks; ++chunk) {
                        uint64_t packed = 0;
                        const size_t width = std::min(size_t{64}, block_dim - chunk * 64);
                        for (size_t k = 0; k < width; ++k) {
                            const size_t i = block + chunk * 64 + k;
                            packed |= static_cast<uint64_t>((query_values[i] >> bit) & 1U)
                                      << (width - 1 - k);
                        }
                        query[query_offset + bit * chunks + chunk] = packed;
                    }
                }
                query_offset += chunks * b_query;
            }

            const float expected = kDelta * static_cast<float>(weighted_intersection) +
                                   kVl * static_cast<float>(data_popcount);
            EXPECT_FLOAT_EQ(
                warmup_ip_x0_q_512(codes, query.data(), kDelta, kVl, dim, b_query), expected
            );
#if defined(__x86_64__) || defined(_M_X64)
            if (cpu::has_avx2()) {
                EXPECT_FLOAT_EQ(
                    simd::warmup_ip_x0_q_512_avx2(
                        codes, query.data(), kDelta, kVl, dim, b_query
                    ),
                    expected
                );
            }
#endif
#if defined(__x86_64__) || defined(_M_X64)
            if (cpu::has_avx512_popcnt()) {
                EXPECT_FLOAT_EQ(
                    simd::warmup_ip_x0_q_512_avx512(
                        codes, query.data(), kDelta, kVl, dim, b_query
                    ),
                    expected
                );
            }
#endif
        }
    }
}

TEST(WarmupIpX0QTest, RejectsQueryWidthsBeyondByte) {
    const std::array<uint8_t, 8> data{};
    const std::array<uint64_t, 9> query{};
    EXPECT_THROW(
        warmup_ip_x0_q_512(data.data(), query.data(), 1.0F, 0.0F, 64, 9),
        std::invalid_argument
    );
#if defined(__x86_64__) || defined(_M_X64)
    if (cpu::has_avx2()) {
        EXPECT_THROW(
            simd::warmup_ip_x0_q_512_avx2(data.data(), query.data(), 1.0F, 0.0F, 64, 9),
            std::invalid_argument
        );
    }
#endif
#if defined(__x86_64__) || defined(_M_X64)
    if (cpu::has_avx512_popcnt()) {
        EXPECT_THROW(
            simd::warmup_ip_x0_q_512_avx512(data.data(), query.data(), 1.0F, 0.0F, 64, 9),
            std::invalid_argument
        );
    }
#endif
}

TEST(SelectExcodeIpFuncTest, ReturnsStableFunctionPointer) {
    for (size_t bits = 0; bits <= 8; ++bits) {
        SCOPED_TRACE(bits);
        const auto ip_func = select_excode_ipfunc(bits);
        ASSERT_NE(ip_func, nullptr);
        ASSERT_EQ(ip_func, select_excode_ipfunc(bits));
#if defined(__x86_64__) || defined(_M_X64)
        if (bits == 8) {
            if (cpu::has_avx512_core()) {
                ASSERT_EQ(ip_func, simd::excode_ipimpl::ip16_fxu8_avx512);
            } else if (cpu::has_avx2()) {
                ASSERT_EQ(ip_func, simd::excode_ipimpl::ip16_fxu8_avx2);
            }
        }
#endif
    }
}

TEST(SelectExcodeIpFuncTest, ZeroExBitsContributesNothing) {
    constexpr size_t kDim = 64;
    std::vector<float> query(kDim);
    std::vector<uint8_t> codes(kDim / 8);

    for (size_t i = 0; i < kDim; ++i) {
        query[i] = static_cast<float>(i) + 1.0F;
    }
    for (size_t i = 0; i < codes.size(); ++i) {
        codes[i] = 0xFF;
    }

    ex_ipfunc ip_func = select_excode_ipfunc(0);
    ASSERT_NE(ip_func, nullptr);
    ASSERT_EQ(ip_func(query.data(), codes.data(), kDim), 0.0F);
}

TEST(SelectExcodeIpFuncTest, RejectsExBitsAboveEight) {
    try {
        select_excode_ipfunc(9);
        FAIL() << "ex_bits above 8 must be rejected";
    } catch (const std::invalid_argument& error) {
        EXPECT_STREQ(error.what(), "ex_bits must be in [0, 8]");
    }
}

TEST(LegacyExcodeIpTest, Ip16Fxu1AvxMatchesReference) {
    constexpr size_t kDim = 64;
    float query[kDim];
    uint8_t codes[kDim / 8];

    for (size_t i = 0; i < kDim; ++i) {
        query[i] = static_cast<float>((i * 37 + 11) % 101) * 0.25F;
    }

    for (size_t i = 0; i < kDim / 8; ++i) {
        codes[i] = static_cast<uint8_t>(i * 53 + 19);
    }

    float expected = 0.0F;
    for (size_t i = 0; i < kDim; ++i) {
        expected += query[i] * static_cast<float>((codes[i / 8] >> (i % 8)) & 1U);
    }
    ASSERT_NEAR(
        rabitqlib::excode_ipimpl::ip16_fxu1_avx(query, codes, kDim), expected, 0.1F
    );
}

TEST(LegacyExcodeIpTest, Ip64Fxu2AvxMatchesReference) {
    constexpr size_t kDim = 64 * 4;
    float query[kDim];
    uint8_t codes[kDim / 4];

    for (size_t i = 0; i < kDim; ++i) {
        query[i] = static_cast<float>((i * 37 + 11) % 101) * 0.25F;
    }

    for (size_t i = 0; i < kDim / 4; ++i) {
        codes[i] = static_cast<uint8_t>(i * 53 + 19);
    }

    float expected = 0.0F;
    for (size_t i = 0; i < kDim; ++i) {
        const uint8_t packed = codes[(i / 64) * 16 + (i % 16)];
        const auto code = static_cast<uint8_t>((packed >> (2 * ((i % 64) / 16))) & 3U);
        expected += query[i] * static_cast<float>(code);
    }
    ASSERT_NEAR(
        rabitqlib::excode_ipimpl::ip64_fxu2_avx(query, codes, kDim), expected, 0.1F
    );
}

// The tests below call deprecated helpers to cover them until they are removed, so
// their deprecation warnings are expected and suppressed for this section only.
#if defined(_MSC_VER) && !defined(__clang__)
#pragma warning(push)
#pragma warning(disable : 4996)
#else
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif

TEST(PackBinaryTest, CompactTailWordsMatchBinaryArithmetic) {
    for (size_t dim : {64U, 96U, 128U, 160U}) {
        std::vector<int> signs(dim);
        std::vector<uint16_t> values(dim);
        std::vector<uint8_t> code(dim / 8 + 1, 0xA5);
        std::vector<uint64_t> transposed((dim + 63) / 64 * 4);
        unsigned expected_count = 0, expected_ip = 0;
        for (size_t i = 0; i < dim; ++i) {
            signs[i] = i % 3 != 0;
            values[i] = (i * 7) % 16;
            expected_count += signs[i];
            expected_ip += signs[i] * values[i];
        }
        pack_binary_to_bytes<uint64_t>(signs.data(), code.data(), dim);
        EXPECT_EQ(code.back(), 0xA5);
        const auto* words = reinterpret_cast<const uint64_t*>(code.data());
        EXPECT_EQ(popcount(words, dim), expected_count);
        EXPECT_EQ(ip_bin_bin(words, words, dim), expected_count);
        new_transpose_bin(values.data(), transposed.data(), dim, 4);
        EXPECT_EQ(ip_x0_q(words, transposed.data(), 1, 0, dim, 4), expected_ip);
        EXPECT_FLOAT_EQ(
            ip_x0_q(words, transposed.data(), 0.5F, 2.0F, dim, 4),
            (0.5F * static_cast<float>(expected_ip)) +
                (2.0F * static_cast<float>(expected_count))
        );
        EXPECT_EQ(
            rabitqlib::warmup_ip_x0_q<4>(words, transposed.data(), 1, 0, dim), expected_ip
        );
    }
}

TEST(DeprecatedSpaceTest, OutOfLineHelpersKeepTheirResults) {
    const std::array<uint8_t, 9> bytes{0xFF, 1, 2, 3, 4, 5, 6, 7, 8};
    EXPECT_EQ(load_unaligned_u64(bytes.data() + 1), 0x0807060504030201ULL);

    EXPECT_EQ(reverse_bits(0x00000001U), 0x80000000U);
    EXPECT_EQ(reverse_bits(0x12345678U), 0x1E6A2C48U);
    EXPECT_EQ(reverse_bits_u64(0x0000000000000001ULL), 0x8000000000000000ULL);
    EXPECT_EQ(reverse_bits_u64(0x0123456789ABCDEFULL), 0xF7B3D591E6A2C480ULL);

    std::array<float, 3> rescaled{1, -2, 3};
    vec_rescale(rescaled.data(), rescaled.size(), 2.0F);
    EXPECT_EQ(rescaled, (std::array<float, 3>{2, -4, 6}));
    std::array<double, 3> rescaled_double{1, -2, 3};
    vec_rescale(rescaled_double.data(), rescaled_double.size(), 0.5);
    EXPECT_EQ(rescaled_double, (std::array<double, 3>{0.5, -1, 1.5}));

    const std::array<float, 4> vec{3, 5, 7, 9};
    const std::array<float, 4> centroid{1, 1, 1, 1};
    std::array<float, 4> normalized{};
    EXPECT_FLOAT_EQ(
        normalize_vec(vec.data(), centroid.data(), normalized.data(), 2.0F, vec.size()),
        10.0F
    );
    EXPECT_EQ(normalized, (std::array<float, 4>{1, 2, 3, 4}));
    // A distance at or below 1e-5 yields the uniform unit vector.
    std::array<double, 4> uniform{};
    const std::array<double, 4> vec_double{3, 5, 7, 9};
    EXPECT_DOUBLE_EQ(
        normalize_vec(vec_double.data(), vec_double.data(), uniform.data(), 0.0, 4), 2.0
    );
    EXPECT_EQ(uniform, (std::array<double, 4>{0.5, 0.5, 0.5, 0.5}));

    const std::array<float, 3> query{0.5F, -1.0F, 2.0F};
    const std::array<uint16_t, 3> codes{2, 3, 4};
    EXPECT_FLOAT_EQ(
        (excode_ipimpl::ip_fxi<float, uint16_t>(query.data(), codes.data(), 3)), 6.0F
    );
    const std::array<double, 3> query_double{0.5, -1.0, 2.0};
    const std::array<int, 3> signed_codes{2, -3, 4};
    EXPECT_DOUBLE_EQ(
        (excode_ipimpl::ip_fxi<double, int>(query_double.data(), signed_codes.data(), 3)),
        12.0
    );

    // Query plane j shares 3 (j = 0) and 2 (j = 1) set bits with the data word and
    // counts 2^j times.
    const std::array<uint64_t, 1> data_word{0b1011};
    const std::array<uint64_t, 2> query_planes{0b1011, 0b0011};
    EXPECT_EQ(ip_byte_bin(query_planes.data(), data_word.data(), 64, 2), 3U + (2U << 1));
    std::array<float, 64> mask_query{};
    mask_query[0] = 1.5F;
    mask_query[1] = 2.0F;
    mask_query[3] = 4.0F;
    mask_query[2] = 100.0F;
    std::array<uint8_t, 8> mask_bytes{};
    std::vector<int> mask_bits(64, 0);
    mask_bits[0] = mask_bits[1] = mask_bits[3] = 1;
    pack_binary_to_bytes<uint64_t>(mask_bits.data(), mask_bytes.data(), 64);
    uint64_t mask_word = 0;
    std::memcpy(&mask_word, mask_bytes.data(), sizeof(mask_word));
    EXPECT_FLOAT_EQ(
        mask_ip_x0_q_old(mask_query.data(), &mask_word, 64),
        mask_ip_x0_q(mask_query.data(), &mask_word, 64)
    );
    EXPECT_FLOAT_EQ(mask_ip_x0_q_old(mask_query.data(), &mask_word, 64), 7.5F);
}

#if defined(_MSC_VER) && !defined(__clang__)
#pragma warning(pop)
#else
#pragma GCC diagnostic pop
#endif
