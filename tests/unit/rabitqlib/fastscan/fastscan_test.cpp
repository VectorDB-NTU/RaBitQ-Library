#include "rabitqlib/fastscan/fastscan.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

#include "estimator_backends.hpp"
#include "fastscan_simd.hpp"
#include "rabitqlib/core/metric.hpp"
#include "rabitqlib/fastscan/data_layout.hpp"
#include "rabitqlib/fastscan/detail/estimator_dispatch.hpp"
#include "rabitqlib/fastscan/detail/lut.hpp"
#include "rabitqlib/fastscan/encoder.hpp"
#include "rabitqlib/fastscan/estimator.hpp"
#include "rabitqlib/fastscan/highacc_fastscan.hpp"
#include "rabitqlib/fastscan/pack_codes.hpp"
#include "rabitqlib/fastscan/query.hpp"
#include "rabitqlib/utils/cpu_features.hpp"

namespace rabitqlib::fastscan {
namespace {

template <typename T>
void check_lut_subset_sums(void (*pack_fn)(size_t, const T*, T*) = pack_lut<T>) {
    const T large = std::numeric_limits<T>::max() / 4;
    const T tiny = std::numeric_limits<T>::denorm_min();
    const std::array<std::array<T, 4>, 5> patterns = {
        {{1, 2, 4, 8},
         {-0.0, -0.0, -0.0, -0.0},
         {large, tiny, -large, 1},
         {tiny, tiny, -tiny, -tiny},
         {-3.5, 0.25, 2, -0.125}}};
    for (size_t dim : {0U, 4U, 8U, 12U, 16U, 64U, 128U, 768U}) {
        for (size_t pattern = 0; pattern < patterns.size(); ++pattern) {
            SCOPED_TRACE(::testing::Message() << "dim=" << dim << " pattern=" << pattern);
            // Offset by one element to avoid requiring SIMD-aligned pointers.
            std::vector<T> query(dim + 1);
            for (size_t d = 0; d < dim; ++d) {
                query[d + 1] = patterns[(pattern + d / 4) % patterns.size()][d % 4];
            }
            const auto original = query;
            std::vector<T> expected(dim * 4 + 2, T{123});
            std::vector<T> actual = expected;
            for (size_t group = 0; group < dim / 4; ++group) {
                for (size_t mask = 0; mask < 16; ++mask) {
                    T sum = 0;
                    // Independently enumerate selected coordinates in input order.
                    for (size_t d = 0; d < 4; ++d) {
                        if ((mask & (8U >> d)) != 0) {
                            sum += query[1 + group * 4 + d];
                        }
                    }
                    expected[1 + group * 16 + mask] = sum;
                }
            }
            pack_fn(dim, query.data() + 1, actual.data() + 1);
            // Compare bits to detect signed-zero changes as well as rounding changes.
            EXPECT_EQ(
                std::memcmp(actual.data(), expected.data(), actual.size() * sizeof(T)), 0
            );
            EXPECT_EQ(
                std::memcmp(query.data(), original.data(), query.size() * sizeof(T)), 0
            );
        }
    }
}

TEST(FastScanLutTest, EverySupportedBackendMatchesOrderedSubsetSumsExactly) {
    check_lut_subset_sums<float>();
    check_lut_subset_sums<double>();
    check_lut_subset_sums<float>(simd::pack_lut_generic);
#if defined(__aarch64__) || defined(_M_ARM64)
    if (cpu::has_neon()) {
        SCOPED_TRACE("NEON");
        check_lut_subset_sums<float>(simd::pack_lut_neon);
    }
#endif
#if defined(__x86_64__) || defined(_M_X64)
    if (cpu::has_avx2()) {
        SCOPED_TRACE("AVX2");
        check_lut_subset_sums<float>(simd::pack_lut_avx2);
    }
#endif
#if defined(__x86_64__) || defined(_M_X64)
    if (cpu::has_avx512_core()) {
        SCOPED_TRACE("AVX512");
        check_lut_subset_sums<float>(simd::pack_lut_avx512);
    }
#endif
}

TEST(FastScanLutTest, ResetOwnsBytesAndReusesStorageWithoutRetainingScratch) {
    constexpr size_t kDim = 64;
    std::array<float, kDim> query{};
    for (size_t i = 0; i < kDim; ++i) {
        query[i] = static_cast<float>(i % 17) - 8;
    }
    for (bool hacc : {false, true}) {
        Lut<float> reused;
        std::vector<uint8_t> expected;
        const size_t bytes = kDim * 4 * (hacc ? 2 : 1);
        {
            std::array<float, kDim * 4> scratch{};
            std::array<uint16_t, kDim * 4> hacc_scratch{};
            reused.reset(query.data(), kDim, scratch.data(), hacc_scratch.data(), hacc);
            expected.assign(reused.lut(), reused.lut() + bytes);
            const auto* storage = reused.lut();
            reused.reset(query.data(), kDim, scratch.data(), hacc_scratch.data(), hacc);
            EXPECT_EQ(reused.lut(), storage);
            scratch.fill(-1234);
            hacc_scratch.fill(0xFFFF);
        }
        EXPECT_TRUE(std::equal(expected.begin(), expected.end(), reused.lut()));
        const Lut<float> fresh(query.data(), kDim, hacc);
        EXPECT_TRUE(std::equal(expected.begin(), expected.end(), fresh.lut()));
        EXPECT_EQ(reused.delta(), fresh.delta());
        EXPECT_EQ(reused.sum_vl(), fresh.sum_vl());
    }
}

TEST(FastScanLutTest, ZeroQueryClearsCodesInStandardAndHighAccuracyModes) {
    for (size_t dim : {32U, 64U, 96U}) {
        for (bool hacc : {false, true}) {
            SCOPED_TRACE(::testing::Message() << dim << "/" << hacc);
            std::vector<float> query(dim, 1.0F), scratch(dim * 4);
            std::vector<uint16_t> hacc_scratch(dim * 4);
            Lut<float> lut(query.data(), dim, hacc);
            const size_t bytes = dim * 4 * (hacc ? 2 : 1);
            ASSERT_TRUE(std::any_of(lut.lut(), lut.lut() + bytes, [](uint8_t value) {
                return value != 0;
            }));
            std::fill(query.begin(), query.end(), 0.0F);
            lut.reset(query.data(), dim, scratch.data(), hacc_scratch.data(), hacc);
            EXPECT_EQ(lut.delta(), 0.0F);
            EXPECT_EQ(lut.sum_vl(), 0.0F);
            EXPECT_TRUE(std::all_of(lut.lut(), lut.lut() + bytes, [](uint8_t value) {
                return value == 0;
            }));
            const Lut<float> fresh(query.data(), dim, hacc);
            EXPECT_EQ(fresh.delta(), 0.0F);
            EXPECT_EQ(fresh.sum_vl(), 0.0F);
            EXPECT_TRUE(std::equal(lut.lut(), lut.lut() + bytes, fresh.lut()));
        }
    }
}

TEST(FastScanLutTest, RejectedResetPreservesOwnedBytesAndFactors) {
    std::array<float, 64> query{};
    query.fill(1);
    std::array<float, 256> scratch{};
    Lut<float> lut(query.data(), query.size());
    const std::vector<uint8_t> bytes(lut.lut(), lut.lut() + 256);
    const float delta = lut.delta(), sum = lut.sum_vl();
    const auto* storage = lut.lut();
    EXPECT_THROW(lut.reset(nullptr, 64, scratch.data()), std::invalid_argument);
    EXPECT_THROW(lut.reset(query.data(), 64, nullptr), std::invalid_argument);
    EXPECT_THROW(lut.reset(query.data(), 15, scratch.data()), std::invalid_argument);
    EXPECT_THROW(
        lut.reset(query.data(), 64, scratch.data(), nullptr, true), std::invalid_argument
    );
    const size_t oversized = std::numeric_limits<size_t>::max() & ~size_t{15};
    EXPECT_THROW(lut.reset(query.data(), oversized, scratch.data()), std::length_error);
    EXPECT_EQ(lut.lut(), storage);
    EXPECT_TRUE(std::equal(bytes.begin(), bytes.end(), lut.lut()));
    EXPECT_EQ(lut.delta(), delta);
    EXPECT_EQ(lut.sum_vl(), sum);
}

TEST(FastScanBatchEstimatorTest, RejectedQueryResetPreservesMetricAndCorrections) {
    std::array<float, 32> values{};
    values.fill(1);
    for (auto metric : {METRIC_L2, METRIC_IP}) {
        BatchQuery<float> query(values.data(), values.size(), metric);
        const auto other_metric = metric == METRIC_L2 ? METRIC_IP : METRIC_L2;
        try {
            query.reset(values.data(), values.size(), nullptr, other_metric);
            FAIL() << "Null scratch must be rejected";
        } catch (const std::invalid_argument& error) {
            EXPECT_STREQ(error.what(), "Lut::reset requires query and LUT scratch");
        }
        query.set_g_add(9);
        EXPECT_EQ(query.g_add(), metric == METRIC_L2 ? 9 : 8);
        EXPECT_EQ(query.g_k1xsumq(), -16.0F);
    }
}

TEST(FastScanPackingTest, MatchesBitReferenceIncludingTailsAndUnalignedBuffers) {
    for (size_t dim : {8U, 16U, 24U, 56U, 64U, 72U, 128U, 768U}) {
        for (size_t num = 0; num <= 65; ++num) {
            SCOPED_TRACE(::testing::Message() << "dim=" << dim << " num=" << num);
            std::vector<uint8_t> input(num * dim / 8 + 1);
            uint32_t state = 42;
            for (auto& value : input) {
                state = state * 1664525U + 1013904223U;
                value = static_cast<uint8_t>(state >> 24);
            }
            const auto original = input;
            const size_t bytes = ((num + 31) / 32) * 32 * (dim / 8);
            std::vector<uint8_t> expected(bytes + 2, 0);
            expected.front() = expected.back() = 0xA5;
            // Scatter individual sign bits to the documented FastScan lane layout.
            // This reference neither gathers columns nor uses the packing permutation.
            for (size_t row = 0; row < num; ++row) {
                const size_t lane = 2 * (row % 8) + (row % 16) / 8;
                for (size_t d = 0; d < dim; ++d) {
                    const uint8_t bit =
                        (input[1 + row * dim / 8 + d / 8] >> (7 - d % 8)) & 1;
                    const size_t offset = (row / 32) * (32 * dim / 8) + (d / 4) * 16 + lane;
                    expected[1 + offset] |= bit << (3 - d % 4 + 4 * ((row % 32) / 16));
                }
            }
            std::vector<uint8_t> actual(bytes + 2, 0xA5);
            pack_codes(dim, input.data() + 1, num, actual.data() + 1);
            EXPECT_EQ(actual, expected);
            EXPECT_EQ(input, original);
        }
    }
}

TEST(FastScanPackingTest, UnpackInvertsPackIncludingTailsAndDoesNotOverrun) {
    for (size_t dim : {8U, 16U, 24U, 56U, 64U, 72U, 128U, 768U}) {
        for (size_t num = 0; num <= 65; ++num) {
            SCOPED_TRACE(::testing::Message() << "dim=" << dim << " num=" << num);
            const size_t cols = dim / 8;
            std::vector<uint8_t> input(num * cols);
            uint32_t state = 7;
            for (auto& value : input) {
                state = state * 1664525U + 1013904223U;
                value = static_cast<uint8_t>(state >> 24);
            }
            std::vector<uint8_t> packed(((num + 31) / 32) * 32 * cols, 0xFF);
            pack_codes(dim, input.data(), num, packed.data());
            const auto packed_original = packed;

            // Guard bytes on both sides detect writes outside the first `num` codes.
            std::vector<uint8_t> output(num * cols + 2, 0xA5);
            unpack_codes(dim, packed.data(), num, output.data() + 1);
            EXPECT_EQ(output.front(), 0xA5);
            EXPECT_EQ(output.back(), 0xA5);
            EXPECT_TRUE(std::equal(input.begin(), input.end(), output.begin() + 1));
            EXPECT_EQ(packed, packed_original);
        }
    }
}

constexpr size_t kMaxDim = 1040;

TEST(FastScanPackingTest, AccumulatesReferenceLutValuesOnEverySupportedBackend) {
    for (size_t dim : {16U, 64U, 128U, 768U, 960U, 1024U, 1040U}) {
        for (size_t num : {1U, 17U, 31U, 32U}) {
            SCOPED_TRACE(::testing::Message() << "dim=" << dim << " num=" << num);
            std::vector<uint8_t> input(num * dim / 8);
            for (size_t i = 0; i < input.size(); ++i) {
                input[i] = static_cast<uint8_t>(i * 73 + i / 7);
            }
            std::vector<uint8_t> packed(32 * dim / 8);
            pack_codes(dim, input.data(), num, packed.data());
            std::vector<uint8_t> lut(dim * 4);
            std::vector<uint16_t> lut_hacc(dim * 4);
            for (size_t i = 0; i < lut.size(); ++i) {
                lut[i] = static_cast<uint8_t>((i * 7 + i / 16) % 32);
                lut_hacc[i] = static_cast<uint16_t>((i * 37 + i / 16) % 4096);
            }
            std::array<int32_t, 32> expected{};
            std::array<int32_t, 32> expected_hacc{};
            for (size_t row = 0; row < 32; ++row) {
                for (size_t group = 0; group < dim / 4; ++group) {
                    const uint8_t byte = row < num ? input[row * dim / 8 + group / 2] : 0;
                    const size_t code = (byte >> (group % 2 == 0 ? 4 : 0)) & 15;
                    expected[row] += lut[group * 16 + code];
                    expected_hacc[row] += lut_hacc[group * 16 + code];
                }
            }
            auto check_backend = [&](auto accumulate_fn, auto transfer_fn, auto hacc_fn) {
                std::array<int32_t, 32> actual{};
                std::array<int32_t, 32> actual_hacc{};
                alignas(64) std::array<uint8_t, kMaxDim * 8> packed_lut{};
                accumulate_fn(packed.data(), lut.data(), actual.data(), dim);
                transfer_fn(lut_hacc.data(), dim, packed_lut.data());
                hacc_fn(packed.data(), packed_lut.data(), actual_hacc.data(), dim);
                EXPECT_EQ(actual, expected);
                EXPECT_EQ(actual_hacc, expected_hacc);
            };
            check_backend(accumulate, transfer_lut_hacc, accumulate_hacc);
            check_backend(
                simd::accumulate_generic,
                simd::transfer_lut_hacc_generic,
                simd::accumulate_hacc_generic
            );
#if defined(__x86_64__) || defined(_M_X64)
            if (cpu::has_avx2()) {
                SCOPED_TRACE("AVX2");
                check_backend(
                    simd::accumulate_avx2,
                    simd::transfer_lut_hacc_generic,
                    simd::accumulate_hacc_avx2
                );
            }
#endif
#if defined(__x86_64__) || defined(_M_X64)
            if (cpu::has_avx512_core()) {
                SCOPED_TRACE("AVX512");
                check_backend(
                    simd::accumulate_avx512,
                    simd::transfer_lut_hacc_avx512,
                    simd::accumulate_hacc_avx512
                );
            }
#endif
        }
    }
}

TEST(FastScanPackingTest, AccumulatesLargeDimensionsWithoutLaneOverflow) {
    for (size_t dim : {1024U, 1040U, 2064U, 5120U}) {
        SCOPED_TRACE(::testing::Message() << "dim=" << dim);
        std::vector<uint8_t> input(kBatchSize * dim / 8);
        for (size_t i = 0; i < input.size(); ++i) {
            input[i] = static_cast<uint8_t>(i * 73 + i / 7);
        }
        std::vector<uint8_t> packed(dim * 4);
        pack_codes(dim, input.data(), kBatchSize, packed.data());

        std::vector<uint8_t> lut(dim * 4);
        for (size_t i = 0; i < lut.size(); ++i) {
            lut[i] = dim <= 1040 ? uint8_t{255}
                                 : static_cast<uint8_t>(255 - (i * 7 + i / 16) % 32);
        }
        std::array<int32_t, kBatchSize> expected{};
        for (size_t row = 0; row < kBatchSize; ++row) {
            for (size_t group = 0; group < dim / 4; ++group) {
                const uint8_t byte = input[row * dim / 8 + group / 2];
                const size_t code = (byte >> (group % 2 == 0 ? 4 : 0)) & 15;
                expected[row] += lut[group * 16 + code];
            }
        }

        auto check_backend = [&](auto accumulate_fn) {
            std::array<int32_t, kBatchSize> actual{};
            accumulate_fn(packed.data(), lut.data(), actual.data(), dim);
            EXPECT_EQ(actual, expected);
        };
        check_backend(accumulate);
        check_backend(simd::accumulate_generic);
#if defined(__x86_64__) || defined(_M_X64)
        if (cpu::has_avx2()) {
            SCOPED_TRACE("AVX2");
            check_backend(simd::accumulate_avx2);
        }
#endif
#if defined(__x86_64__) || defined(_M_X64)
        if (cpu::has_avx512_core()) {
            SCOPED_TRACE("AVX512");
            check_backend(simd::accumulate_avx512);
        }
#endif
    }
}

TEST(FastScanHighAccuracyTest, AccumulatesLargeDimensionsWithoutLaneOverflow) {
    for (size_t dim : {1024U, 1040U, 2064U, 5120U}) {
        for (bool uniform_lut : {false, true}) {
            SCOPED_TRACE(
                ::testing::Message() << "dim=" << dim << " uniform=" << uniform_lut
            );
            std::vector<uint8_t> input(kBatchSize * dim / 8);
            for (size_t i = 0; i < input.size(); ++i) {
                input[i] = static_cast<uint8_t>(i * 73 + i / 7);
            }
            std::vector<uint8_t> packed(dim * 4);
            pack_codes(dim, input.data(), kBatchSize, packed.data());

            std::vector<uint16_t> lut(dim * 4);
            for (size_t i = 0; i < lut.size(); ++i) {
                lut[i] = uniform_lut ? std::numeric_limits<uint16_t>::max()
                                     : static_cast<uint16_t>(i * 911 + i / 16 * 37);
            }
            std::array<int32_t, kBatchSize> expected{};
            for (size_t row = 0; row < kBatchSize; ++row) {
                for (size_t group = 0; group < dim / 4; ++group) {
                    const uint8_t byte = input[row * dim / 8 + group / 2];
                    const size_t code = (byte >> (group % 2 == 0 ? 4 : 0)) & 15;
                    expected[row] += lut[group * 16 + code];
                }
            }

            auto check_backend = [&](auto transfer_fn, auto accumulate_fn) {
                std::vector<uint8_t> packed_lut(dim * 8);
                std::array<int32_t, kBatchSize> actual{};
                transfer_fn(lut.data(), dim, packed_lut.data());
                accumulate_fn(packed.data(), packed_lut.data(), actual.data(), dim);
                EXPECT_EQ(actual, expected);
            };
            check_backend(transfer_lut_hacc, accumulate_hacc);
            check_backend(simd::transfer_lut_hacc_generic, simd::accumulate_hacc_generic);
#if defined(__x86_64__) || defined(_M_X64)
            if (cpu::has_avx2()) {
                SCOPED_TRACE("AVX2");
                check_backend(simd::transfer_lut_hacc_generic, simd::accumulate_hacc_avx2);
            }
#endif
#if defined(__x86_64__) || defined(_M_X64)
            if (cpu::has_avx512_core()) {
                SCOPED_TRACE("AVX512");
                check_backend(simd::transfer_lut_hacc_avx512, simd::accumulate_hacc_avx512);
            }
#endif
        }
    }
}

TEST(FastScanHighAccuracyTest, RejectsAccumulationsExceedingInt32Range) {
    constexpr size_t kDim = 131088;
    std::vector<uint8_t> codes(kDim * 4, 0);
    std::vector<uint16_t> lut(kDim * 4, std::numeric_limits<uint16_t>::max());
    std::vector<uint8_t> packed_lut(kDim * 8);

    auto check_backend = [&](auto transfer_fn, auto accumulate_fn) {
        std::array<int32_t, kBatchSize> result;
        result.fill(42);
        transfer_fn(lut.data(), kDim, packed_lut.data());
        EXPECT_THROW(
            accumulate_fn(codes.data(), packed_lut.data(), result.data(), kDim),
            std::overflow_error
        );
        EXPECT_TRUE(std::all_of(result.begin(), result.end(), [](int32_t value) {
            return value == 42;
        }));
    };
    check_backend(transfer_lut_hacc, accumulate_hacc);
    check_backend(simd::transfer_lut_hacc_generic, simd::accumulate_hacc_generic);
#if defined(__x86_64__) || defined(_M_X64)
    if (cpu::has_avx2()) {
        SCOPED_TRACE("AVX2");
        check_backend(simd::transfer_lut_hacc_generic, simd::accumulate_hacc_avx2);
    }
#endif
#if defined(__x86_64__) || defined(_M_X64)
    if (cpu::has_avx512_core()) {
        SCOPED_TRACE("AVX512");
        check_backend(simd::transfer_lut_hacc_avx512, simd::accumulate_hacc_avx512);
    }
#endif
}

TEST(FastScanHighAccuracyTest, RejectsDimensionsThatCannotFillASimdBlock) {
    std::array<uint16_t, 16 * 3> lut{};
    std::array<uint8_t, 16 * 3 * 2> packed_lut{};
    std::array<uint8_t, 16 * 3> codes{};
    std::array<int32_t, 32> low_result{};
    std::array<int32_t, 32> result{};

    for (size_t dim : {0U, 4U, 8U, 12U, 20U}) {
        EXPECT_THROW(
            accumulate(codes.data(), packed_lut.data(), low_result.data(), dim),
            std::invalid_argument
        );
        EXPECT_THROW(
            transfer_lut_hacc(lut.data(), dim, packed_lut.data()), std::invalid_argument
        );
        EXPECT_THROW(
            accumulate_hacc(codes.data(), packed_lut.data(), result.data(), dim),
            std::invalid_argument
        );
        std::vector<float> query(dim);
        EXPECT_THROW((Lut<float>(query.data(), dim, true)), std::invalid_argument);
        EXPECT_THROW((Lut<float>(query.data(), dim, false)), std::invalid_argument);
    }
}

#if defined(__x86_64__) || defined(_M_X64)
TEST(FastScanHighAccuracyTest, Avx512TransferAcceptsUnalignedOutput) {
    if (!cpu::has_avx512_core()) {
        GTEST_SKIP() << "AVX512 is not supported on this CPU";
    }

    constexpr size_t kDim = 64;
    std::array<uint16_t, kDim * 4> lut{};
    for (size_t i = 0; i < lut.size(); ++i) {
        lut[i] = static_cast<uint16_t>((i * 977U) & 0xffffU);
    }

    std::array<uint8_t, kDim * 8> expected{};
    constexpr size_t kGroupsPerRegister = 4;
    constexpr size_t kBytesPerRegisterPair = 128;
    constexpr size_t kBytesPerGroup = 16;
    constexpr size_t kHighByteOffset = 64;
    for (size_t group = 0; group < kDim / 4; ++group) {
        const size_t low_offset = (group / kGroupsPerRegister * kBytesPerRegisterPair) +
                                  (group % kGroupsPerRegister * kBytesPerGroup);
        for (size_t entry = 0; entry < 16; ++entry) {
            const uint16_t value = lut[group * 16 + entry];
            expected[low_offset + entry] = static_cast<uint8_t>(value);
            expected[low_offset + kHighByteOffset + entry] =
                static_cast<uint8_t>(value >> 8);
        }
    }

    alignas(16) std::array<uint8_t, (kDim * 8) + 1> storage{};
    ASSERT_NE(reinterpret_cast<uintptr_t>(storage.data() + 1) % 16, uintptr_t{0});
    simd::transfer_lut_hacc_avx512(lut.data(), kDim, storage.data() + 1);
    EXPECT_TRUE(std::equal(expected.begin(), expected.end(), storage.begin() + 1));
}

#endif

TEST(FastScanBatchEstimatorTest, CollinearResidualKeepsFiniteLowerBounds) {
    using Estimator = decltype(&rabitqlib::simd::split_batch_estdist);
    std::vector<Estimator> backends{
        rabitqlib::simd::split_batch_estdist, rabitqlib::simd::split_batch_estdist_generic};
#if defined(__x86_64__) || defined(_M_X64)
    if (cpu::has_avx2()) {
        backends.push_back(rabitqlib::simd::split_batch_estdist_avx2);
    }
#endif
#if defined(__x86_64__) || defined(_M_X64)
    if (cpu::has_avx512_core()) {
        backends.push_back(rabitqlib::simd::split_batch_estdist_avx512);
    }
#endif

    constexpr size_t kDim = 512;
    std::array<float, kDim> data;
    data.fill(0.1F);
    const std::array<float, kDim> centroid{};
    for (MetricType metric : {METRIC_L2, METRIC_IP}) {
        std::vector<char> storage(BatchDataMap<float>::data_bytes(kDim), 0);
        quant::quantize_one_batch(
            data.data(), centroid.data(), 1, kDim, storage.data(), metric
        );
        for (bool hacc : {false, true}) {
            SCOPED_TRACE(
                ::testing::Message()
                << "metric=" << static_cast<int>(metric) << " hacc=" << hacc
            );
            SplitBatchQuery<float> query(data.data(), kDim, 3, metric, hacc);
            query.set_g_add(std::sqrt(static_cast<float>(kDim)) * 0.1F);
            for (auto backend : backends) {
                std::array<float, kBatchSize> distance{}, lower{}, ip{};
                backend(
                    storage.data(),
                    query,
                    kDim,
                    distance.data(),
                    lower.data(),
                    ip.data(),
                    hacc
                );
                EXPECT_TRUE(std::isfinite(distance[0]));
                EXPECT_TRUE(std::isfinite(lower[0]));
                EXPECT_LE(lower[0], distance[0]);
                // IVF must be able to admit this candidate into an empty search buffer.
                EXPECT_LT(lower[0], std::numeric_limits<float>::max());
            }
        }
    }
}

#if defined(__x86_64__) || defined(_M_X64)
TEST(FastScanBatchEstimatorTest, Avx512RejectsInvalidDimensionsBeforeReadingBuffers) {
    if (!cpu::has_avx512_core()) {
        GTEST_SKIP() << "AVX-512 is unavailable";
    }
    const std::array<float, 32> values{};
    const SplitBatchQuery<float> split_query(values.data(), values.size(), 3);
    const BatchQuery<float> query;
    for (size_t dim : {0U, 15U, 17U}) {
        for (bool hacc : {false, true}) {
            EXPECT_THROW(
                rabitqlib::simd::split_batch_estdist_avx512(
                    nullptr, split_query, dim, nullptr, nullptr, nullptr, hacc
                ),
                std::invalid_argument
            );
        }
        EXPECT_THROW(
            rabitqlib::simd::qg_batch_estdist_avx512(nullptr, query, dim, nullptr),
            std::invalid_argument
        );
    }
}
#endif

TEST(FastScanBatchEstimatorTest, BackendsMatchScalarCorrectionAcrossChunksAndTailBatches) {
    using Estimator = decltype(&rabitqlib::simd::split_batch_estdist);
    std::vector<Estimator> backends{
        rabitqlib::simd::split_batch_estdist, rabitqlib::simd::split_batch_estdist_generic};
#if defined(__x86_64__) || defined(_M_X64)
    if (cpu::has_avx2()) {
        backends.push_back(rabitqlib::simd::split_batch_estdist_avx2);
    }
#endif
#if defined(__x86_64__) || defined(_M_X64)
    if (cpu::has_avx512_core()) {
        backends.push_back(rabitqlib::simd::split_batch_estdist_avx512);
    }
#endif
    for (size_t dim : {16U, 64U, 128U, 1024U, 1040U, 4096U}) {
        for (bool hacc : {false, true}) {
            for (auto metric : {METRIC_L2, METRIC_IP}) {
                SCOPED_TRACE(::testing::Message() << dim << " " << hacc << " " << metric);
                std::vector<float> query(dim, 1.0F);
                SplitBatchQuery<float> q(query.data(), dim, 3, metric, hacc);
                q.set_g_add(3.0F, 2.0F);
                // An unaligned batch with only 17 logical rows still has 32 physical lanes.
                std::vector<char> storage(BatchDataMap<float>::data_bytes(dim) + 1);
                BatchDataMap<float> batch(storage.data() + 1, dim);
                std::vector<uint8_t> codes(17 * dim / 8);
                for (size_t i = 0; i < codes.size(); ++i) {
                    codes[i] = static_cast<uint8_t>(i * 73 + i / 7);
                }
                pack_codes(dim, codes.data(), 17, batch.bin_code());
                for (size_t lane = 0; lane < kBatchSize; ++lane) {
                    batch.f_add()[lane] = static_cast<float>(lane) + 10.0F;
                    batch.f_rescale()[lane] = lane % 2 == 0 ? 0.125F : -0.25F;
                    batch.f_error()[lane] = static_cast<float>(lane) / 32.0F;
                }
                // With a constant-one query, LUT entries depend only on sign-bit count.
                std::array<int32_t, 5> lut{};
                const float inverse_delta = 1.0F / q.delta();
                for (size_t count = 0; count < lut.size(); ++count) {
                    lut[count] = static_cast<int32_t>(
                        std::nearbyint(static_cast<float>(count) * inverse_delta)
                    );
                }
                std::array<double, kBatchSize> expected_ip{}, expected_dist{},
                    expected_low{};
                for (size_t lane = 0; lane < kBatchSize; ++lane) {
                    int32_t sum = 0;
                    for (size_t group = 0; group < dim / 4; ++group) {
                        const uint8_t byte =
                            lane < 17 ? codes[lane * dim / 8 + group / 2] : 0;
                        const unsigned code = (byte >> (group % 2 == 0 ? 4 : 0)) & 15;
                        unsigned count = 0;
                        for (unsigned bit = 0; bit < 4; ++bit) {
                            count += (code >> bit) & 1U;
                        }
                        sum += lut[count];
                    }
                    expected_ip[lane] =
                        static_cast<double>(q.delta()) * sum + q.sum_vl_lut();
                    expected_dist[lane] = static_cast<float>(batch.f_add()[lane]) +
                                          q.g_add() +
                                          static_cast<float>(batch.f_rescale()[lane]) *
                                              (expected_ip[lane] + q.g_k1xsumq());
                    expected_low[lane] =
                        expected_dist[lane] -
                        static_cast<float>(batch.f_error()[lane]) * q.g_error();
                }
                for (auto backend : backends) {
                    std::array<float, kBatchSize + 2> dist, low, ip;
                    dist.fill(12345.0F);
                    low.fill(12345.0F);
                    ip.fill(12345.0F);
                    backend(
                        storage.data() + 1,
                        q,
                        dim,
                        dist.data() + 1,
                        low.data() + 1,
                        ip.data() + 1,
                        hacc
                    );
                    for (size_t lane = 0; lane < kBatchSize; ++lane) {
                        const double tolerance = 2e-6 * static_cast<double>(dim);
                        EXPECT_NEAR(ip[lane + 1], expected_ip[lane], tolerance);
                        EXPECT_NEAR(dist[lane + 1], expected_dist[lane], tolerance);
                        EXPECT_NEAR(low[lane + 1], expected_low[lane], tolerance);
                    }
                    for (const auto* output : {&dist, &low, &ip}) {
                        EXPECT_EQ(output->front(), 12345.0F);
                        EXPECT_EQ(output->back(), 12345.0F);
                    }
                }
            }
        }
    }
}

TEST(FastScanHighAccuracyTest, AccumulatesAcrossChunks) {
    constexpr size_t kDim = 4096;
    std::vector<float> query(kDim, 1.0F);
    SplitBatchQuery<float> q_obj(query.data(), kDim, 3, METRIC_L2, true);

    std::vector<char> batch_data(BatchDataMap<float>::data_bytes(kDim));
    BatchDataMap<float> batch(batch_data.data(), kDim);
    std::fill_n(batch.bin_code(), kDim * fastscan::kBatchSize / 8, uint8_t{0xff});
    std::fill_n(batch.f_add(), fastscan::kBatchSize, 0.0F);
    std::fill_n(batch.f_rescale(), fastscan::kBatchSize, 1.0F);
    std::fill_n(batch.f_error(), fastscan::kBatchSize, 0.0F);

    const int32_t scalar_accumulator = int32_t{65535} * static_cast<int32_t>(kDim / 4);
    const float expected_ip =
        q_obj.delta() * static_cast<float>(scalar_accumulator) + q_obj.sum_vl_lut();
    const float expected_distance = expected_ip + q_obj.g_k1xsumq();

    std::array<float, fastscan::kBatchSize> estimated{};
    std::array<float, fastscan::kBatchSize> lower{};
    std::array<float, fastscan::kBatchSize> inner_products{};
    split_batch_estdist(
        batch_data.data(),
        q_obj,
        kDim,
        estimated.data(),
        lower.data(),
        inner_products.data(),
        true
    );

    for (size_t lane = 0; lane < fastscan::kBatchSize; ++lane) {
        EXPECT_TRUE(std::isfinite(estimated[lane]));
        EXPECT_FLOAT_EQ(inner_products[lane], expected_ip);
        EXPECT_FLOAT_EQ(estimated[lane], expected_distance);
        EXPECT_FLOAT_EQ(lower[lane], expected_distance);
    }
}

}  // namespace
}  // namespace rabitqlib::fastscan
