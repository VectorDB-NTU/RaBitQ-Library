#include "rabitqlib/core/rotator.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <numeric>
#include <random>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "rabitqlib/core/detail/simd/rotator_dispatch.hpp"
#include "rabitqlib/utils/cpu_features.hpp"
#include "rabitqlib/utils/memory.hpp"
#include "rabitqlib/utils/tools.hpp"
#include "rotator_backends.hpp"
#include "rotator_traits.hpp"

using namespace rabitqlib;

class RotatorTest : public ::testing::Test {
   protected:
    size_t dim = 128;
};

// Test that FhtBlockRotator is chosen by default
TEST_F(RotatorTest, DefaultRotatorType) {
    std::unique_ptr<Rotator<float>> rotator(choose_rotator<float>(dim));
    ASSERT_NE(rotator, nullptr);
    EXPECT_NE(dynamic_cast<rotator_impl::FhtBlockRotator*>(rotator.get()), nullptr);

    // FhtBlockRotator pads to multiple of 32
    size_t padded_dim = rotator->size();
    EXPECT_EQ(padded_dim % 32, 0);
    EXPECT_GE(padded_dim, dim);
}

TEST_F(RotatorTest, RejectsPaddedDimensionSmallerThanInput) {
    EXPECT_THROW(
        (std::unique_ptr<Rotator<float>>(
            choose_rotator<float>(dim, RotatorType::FhtKacRotator, dim / 2)
        )),
        std::invalid_argument
    );
    EXPECT_THROW(
        (std::unique_ptr<Rotator<float>>(
            choose_rotator<float>(dim, RotatorType::MatrixRotator, dim / 2)
        )),
        std::invalid_argument
    );
}

TEST_F(RotatorTest, RejectsZeroDimension) {
    EXPECT_THROW(
        (std::unique_ptr<Rotator<float>>(
            choose_rotator<float>(0, RotatorType::FhtKacRotator)
        )),
        std::invalid_argument
    );
    EXPECT_THROW(
        (std::unique_ptr<Rotator<float>>(
            choose_rotator<float>(0, RotatorType::MatrixRotator)
        )),
        std::invalid_argument
    );
}

TEST(FhtRotatorTest, PadsToThirtyTwoAndAcceptsLegacyPadding) {
    for (size_t dim : {64U, 65U, 95U, 96U, 97U, 127U, 128U, 129U}) {
        SCOPED_TRACE(dim);
        std::unique_ptr<Rotator<float>> rotator(choose_rotator<float>(dim));
        EXPECT_EQ(rotator->size(), (dim + 31) / 32 * 32);
        const size_t legacy_padded = (dim + 63) / 64 * 64;
        std::unique_ptr<Rotator<float>> legacy(
            choose_rotator<float>(dim, RotatorType::FhtKacRotator, legacy_padded, 42)
        );
        EXPECT_EQ(legacy->size(), legacy_padded);
        std::vector<char> state(legacy->dump_bytes());
        legacy->save(state.data());
        std::unique_ptr<Rotator<float>> loaded(
            choose_rotator<float>(dim, RotatorType::FhtKacRotator, legacy_padded, 43)
        );
        loaded->load(state.data());
        std::mt19937 generator(42);
        std::uniform_real_distribution<float> uniform(-1.0F, 1.0F);
        std::vector<float> input(dim);
        std::generate(input.begin(), input.end(), [&] { return uniform(generator); });
        std::vector<float> expected(legacy_padded), actual(legacy_padded);
        legacy->rotate(input.data(), expected.data());
        loaded->rotate(input.data(), actual.data());
        EXPECT_EQ(actual, expected);
    }
    EXPECT_THROW((rotator_impl::FhtKacRotator(65, 72)), std::invalid_argument);
    EXPECT_THROW((rotator_impl::FhtKacRotator(65, 80)), std::invalid_argument);
    EXPECT_THROW(
        (std::unique_ptr<Rotator<float>>(
            choose_rotator<float>(65, RotatorType::FhtKacRotator, 80)
        )),
        std::invalid_argument
    );
    EXPECT_THROW(
        (std::unique_ptr<Rotator<float>>(
            choose_rotator<float>(65, RotatorType::FhtKacRotator, 72)
        )),
        std::invalid_argument
    );
    EXPECT_THROW(
        (std::unique_ptr<Rotator<float>>(choose_rotator<float>(63))), std::invalid_argument
    );
    EXPECT_THROW(
        (rotator_impl::padding_requirement(
            std::numeric_limits<size_t>::max(), RotatorType::FhtKacRotator
        )),
        std::invalid_argument
    );
}

TEST(FhtRotatorTest, LargeDimensionsPreserveNormAndSavedRotation) {
    for (size_t dim : {65U, 97U, 4095U, 4096U, 16384U, 16385U, 65535U, 65536U}) {
        SCOPED_TRACE(dim);
        std::unique_ptr<Rotator<float>> rotator(choose_rotator<float>(dim));
        std::vector<float> data(dim), rotated(rotator->size()), restored(rotator->size());
        for (size_t i = 0; i < dim; ++i) {
            data[i] = std::sin(static_cast<float>(i) * 0.13F);
        }
        rotator->rotate(data.data(), rotated.data());
        double input_norm = 0, output_norm = 0;
        for (float value : data) {
            input_norm += static_cast<double>(value) * value;
        }
        for (float value : rotated) {
            ASSERT_TRUE(std::isfinite(value));
            output_norm += static_cast<double>(value) * value;
        }
        EXPECT_NEAR(output_norm, input_norm, input_norm * 2e-6);
        std::vector<char> state(rotator->dump_bytes());
        rotator->save(state.data());
        std::unique_ptr<Rotator<float>> loaded(choose_rotator<float>(dim));
        loaded->load(state.data());
        loaded->rotate(data.data(), restored.data());
        EXPECT_EQ(restored, rotated);
    }
}

TEST(FhtRotatorTest, RejectsUnaddressableDimensionsBeforeAllocation) {
    EXPECT_THROW(
        (rotator_impl::FhtKacRotator(64, std::numeric_limits<size_t>::max() - 63)),
        std::invalid_argument
    );
    EXPECT_THROW(
        (std::unique_ptr<Rotator<float>>(choose_rotator<float>(
            rotator_impl::FhtKacRotator::kMaxDim + 1, RotatorType::FhtKacRotator
        ))),
        std::invalid_argument
    );
    EXPECT_THROW(
        (rotator_impl::FhtBlockRotator(64, std::numeric_limits<size_t>::max() - 63)),
        std::invalid_argument
    );
    EXPECT_THROW(
        (std::unique_ptr<Rotator<float>>(choose_rotator<float>(
            rotator_impl::FhtBlockRotator::kMaxDim + 1, RotatorType::FhtBlockRotator
        ))),
        std::invalid_argument
    );
}

TEST(FhtDispatchTest, BackendsMatchScalarButterfliesAndPadding) {
    std::vector<decltype(&simd::fht_rotate)> backends{
        simd::fht_rotate_generic, simd::fht_rotate};
#if defined(__x86_64__) || defined(_M_X64)
    if (cpu::has_avx2()) {
        backends.push_back(simd::fht_rotate_avx2);
    }
#endif
#if defined(__x86_64__) || defined(_M_X64)
    if (cpu::has_avx512_core()) {
        backends.push_back(simd::fht_rotate_avx512);
    }
#endif
#if defined(__aarch64__) || defined(_M_ARM64)
    if (cpu::has_neon()) {
        backends.push_back(simd::fht_rotate_neon);
    }
#endif
    for (size_t dim : {64U,   65U,   95U,   96U,    97U,    127U,   128U,   129U,  192U,
                       193U,  256U,  512U,  960U,   1024U,  2048U,  2049U,  4095U, 4096U,
                       4097U, 8192U, 8193U, 16384U, 16385U, 32768U, 65535U, 65536U}) {
        SCOPED_TRACE(dim);
        for (size_t multiple : {32U, 64U}) {
            const size_t padded = (dim + multiple - 1) / multiple * multiple;
            SCOPED_TRACE(padded);
            size_t trunc = 1;
            while (trunc * 2 <= dim) {
                trunc *= 2;
            }
            const float fac = 1.0F / std::sqrt(static_cast<float>(trunc));
            std::vector<uint8_t> flip(4 * padded / 8);
            for (size_t i = 0; i < flip.size(); ++i) {
                flip[i] = static_cast<uint8_t>(i * 73 + 13);
            }
            std::vector<float> data(dim + 1), expected(padded, 0);
            for (size_t i = 0; i < dim; ++i) {
                data[i + 1] = std::sin(static_cast<float>(i) * 0.13F);
                expected[i] = data[i + 1];
            }
            for (size_t pass = 0; pass < 4; ++pass) {
                for (size_t i = 0; i < padded; ++i) {
                    if ((flip[pass * padded / 8 + i / 8] >> (i % 8)) & 1) {
                        expected[i] = -expected[i];
                    }
                }
                const size_t start = pass % 2 == 0 ? 0 : padded - trunc;
                for (size_t width = 1; width < trunc; width *= 2) {
                    for (size_t block = 0; block < trunc; block += width * 2) {
                        for (size_t i = 0; i < width; ++i) {
                            const size_t x = start + block + i, y = x + width;
                            const float a = expected[x], b = expected[y];
                            expected[x] = a + b;
                            expected[y] = a - b;
                        }
                    }
                }
                for (size_t i = start; i < start + trunc; ++i) {
                    expected[i] *= fac;
                }
                if (padded != trunc) {
                    for (size_t i = 0; i < padded / 2; ++i) {
                        const float a = expected[i], b = expected[i + padded / 2];
                        expected[i] = a + b;
                        expected[i + padded / 2] = a - b;
                    }
                }
            }
            if (padded != trunc) {
                for (float& value : expected) {
                    value *= 0.25F;
                }
            }
            for (auto backend : backends) {
                std::vector<float> actual(padded + 2, 12345);
                backend(
                    data.data() + 1, actual.data() + 1, dim, padded, trunc, fac, flip.data()
                );
                for (size_t i = 0; i < padded; ++i) {
                    EXPECT_NEAR(actual[i + 1], expected[i], 2e-5F);
                }
                EXPECT_EQ(actual.front(), 12345);
                EXPECT_EQ(actual.back(), 12345);
            }
        }
    }
}

// Rotators allow in-place calls, so every backend must accept an output that
// overlaps its input. Run under ASan to catch overlapping memcpy.
TEST(FhtDispatchTest, BackendsAcceptOverlappingInputAndOutput) {
    std::vector<decltype(&simd::fht_rotate)> backends{
        simd::fht_rotate_generic, simd::fht_rotate};
#if defined(__x86_64__) || defined(_M_X64)
    if (cpu::has_avx2()) {
        backends.push_back(simd::fht_rotate_avx2);
    }
    if (cpu::has_avx512_core()) {
        backends.push_back(simd::fht_rotate_avx512);
    }
#endif
#if defined(__aarch64__) || defined(_M_ARM64)
    if (cpu::has_neon()) {
        backends.push_back(simd::fht_rotate_neon);
    }
#endif
    for (size_t dim : {64U, 65U, 127U, 128U, 193U, 960U, 4097U}) {
        SCOPED_TRACE(dim);
        const size_t padded = (dim + 31) / 32 * 32;
        size_t trunc = 64;
        while (trunc * 2 <= dim) {
            trunc *= 2;
        }
        const float fac = 1.0F / std::sqrt(static_cast<float>(trunc));
        std::vector<uint8_t> flip(padded / 2);
        for (size_t i = 0; i < flip.size(); ++i) {
            flip[i] = static_cast<uint8_t>(i * 73 + i / 7);
        }
        std::vector<float> input(dim);
        for (size_t i = 0; i < dim; ++i) {
            input[i] = std::sin(static_cast<float>(i) * 0.13F);
        }
        for (auto backend : backends) {
            std::vector<float> expected(padded);
            backend(input.data(), expected.data(), dim, padded, trunc, fac, flip.data());
            for (size_t offset : {0U, 1U}) {
                SCOPED_TRACE(offset);
                std::vector<float> actual(padded + 2, 12345);
                std::copy(input.begin(), input.end(), actual.begin() + 1);
                backend(
                    actual.data() + 1,
                    actual.data() + offset,
                    dim,
                    padded,
                    trunc,
                    fac,
                    flip.data()
                );
                EXPECT_EQ(
                    std::memcmp(
                        actual.data() + offset, expected.data(), padded * sizeof(float)
                    ),
                    0
                );
                EXPECT_EQ(actual.back(), 12345);
            }
        }
    }
}

TEST(FhtDispatchTest, PreservesZeroNormAndInnerProduct) {
    std::vector<decltype(&simd::fht_rotate)> backends{
        simd::fht_rotate_generic, simd::fht_rotate};
#if defined(__x86_64__) || defined(_M_X64)
    if (cpu::has_avx2()) {
        backends.push_back(simd::fht_rotate_avx2);
    }
#endif
#if defined(__x86_64__) || defined(_M_X64)
    if (cpu::has_avx512_core()) {
        backends.push_back(simd::fht_rotate_avx512);
    }
#endif
#if defined(__aarch64__) || defined(_M_ARM64)
    if (cpu::has_neon()) {
        backends.push_back(simd::fht_rotate_neon);
    }
#endif
    for (size_t dim : {64U, 65U, 97U, 128U, 192U, 256U, 512U, 4097U, 65536U}) {
        SCOPED_TRACE(dim);
        for (size_t multiple : {32U, 64U}) {
            const size_t padded = (dim + multiple - 1) / multiple * multiple;
            SCOPED_TRACE(padded);
            size_t trunc = 1;
            while (trunc * 2 <= dim) {
                trunc *= 2;
            }
            const float fac = 1.0F / std::sqrt(static_cast<float>(trunc));
            std::vector<uint8_t> flip(padded / 2, 0xA5);
            std::vector<float> a(dim, 0), b(dim), rotated_a(padded), rotated_b(padded);
            a[dim - 1] = 1;  // Exercise the padded tail with an impulse.
            for (size_t i = 0; i < dim; ++i) {
                b[i] = i % 2 == 0 ? 1.0F : -1.0F;
            }
            for (auto backend : backends) {
                backend(a.data(), rotated_a.data(), dim, padded, trunc, fac, flip.data());
                backend(b.data(), rotated_b.data(), dim, padded, trunc, fac, flip.data());
                double norm_a = 0, norm_b = 0, dot = 0;
                for (size_t i = 0; i < padded; ++i) {
                    norm_a += static_cast<double>(rotated_a[i]) * rotated_a[i];
                    norm_b += static_cast<double>(rotated_b[i]) * rotated_b[i];
                    dot += static_cast<double>(rotated_a[i]) * rotated_b[i];
                }
                EXPECT_NEAR(norm_a, 1.0, 2e-6);
                EXPECT_NEAR(norm_b, static_cast<double>(dim), 2e-6 * dim);
                EXPECT_NEAR(dot, b.back(), 2e-6);
                std::vector<float> zero(dim, 0);
                backend(
                    zero.data(), rotated_a.data(), dim, padded, trunc, fac, flip.data()
                );
                for (float value : rotated_a) {
                    EXPECT_EQ(value, 0.0F);
                }
            }
        }
    }
}

TEST(MatrixRotatorTest, PreservesOverlappingInputAndOutput) {
    rotator_impl::MatrixRotator<float> rotator(3, 3);
    const float matrix[] = {1, 2, 3, 4, 5, 6, 7, 8, 9};
    rotator.load(reinterpret_cast<const char*>(matrix));
    for (size_t offset : {0U, 1U}) {
        float data[] = {1, 2, 3, 0};
        rotator.rotate(data, data + offset);
        EXPECT_FLOAT_EQ(data[offset], 30);
        EXPECT_FLOAT_EQ(data[offset + 1], 36);
        EXPECT_FLOAT_EQ(data[offset + 2], 42);
    }
}

TEST(FlipSignTest, BackendsPreserveBitsAndUnalignedBuffers) {
    std::vector<decltype(&simd::flip_sign)> backends{
        simd::flip_sign_generic, rotator_impl::flip_sign};
#if defined(__aarch64__) || defined(_M_ARM64)
    if (cpu::has_neon()) {
        backends.push_back(simd::flip_sign_neon);
    }
#endif
#if defined(__x86_64__) || defined(_M_X64)
    if (cpu::has_avx2()) {
        backends.push_back(simd::flip_sign_avx2);
    }
    if (cpu::has_avx512_core()) {
        backends.push_back(simd::flip_sign_avx512);
    }
#endif
    // Signed zeros, infinities, quiet NaN payloads, subnormals and finite values.
    const std::array<uint32_t, 8> values{
        0, 0x80000000U, 0x7f800000U, 0xff800000U, 0x7fc12345U, 0xffc54321U, 1, 0x3f812345U};
    for (size_t dim : {64U, 96U, 128U, 160U}) {
        for (unsigned mask = 0; mask <= 256; ++mask) {
            SCOPED_TRACE(::testing::Message() << "dim=" << dim << " mask=" << mask);
            std::vector<uint8_t> flip(dim / 8 + 1);
            // The final pattern retains distinct bytes from the old FlipWorks case.
            for (size_t i = 0; i < dim / 8; ++i) {
                flip[i + 1] = static_cast<uint8_t>(mask == 256 ? i : mask);
            }
            for (auto backend : backends) {
                std::vector<float> data(dim + 2);
                std::vector<uint32_t> expected(dim);
                data.front() = data.back() = 12345;
                for (size_t i = 0; i < dim; ++i) {
                    if (mask == 256) {
                        data[i + 1] = static_cast<float>(i + 1);
                    } else {
                        std::memcpy(&data[i + 1], &values[i % 8], sizeof(float));
                    }
                    std::memcpy(&expected[i], &data[i + 1], sizeof(uint32_t));
                    expected[i] ^= uint32_t{(flip[1 + i / 8] >> (i % 8)) & 1U} << 31;
                }
                backend(flip.data() + 1, data.data() + 1, dim);
                for (size_t i = 0; i < dim; ++i) {
                    uint32_t actual;
                    std::memcpy(&actual, &data[i + 1], sizeof(actual));
                    EXPECT_EQ(actual, expected[i]);
                }
                EXPECT_EQ(data.front(), 12345);
                EXPECT_EQ(data.back(), 12345);
            }
        }
    }
}

TEST(KacsWalkTest, BackendsMatchScalarAndRespectBufferBounds) {
    std::vector<decltype(&simd::kacs_walk)> backends{simd::kacs_walk};
#if defined(__aarch64__) || defined(_M_ARM64)
    if (cpu::has_neon()) {
        backends.push_back(simd::kacs_walk_neon);
    }
#endif
#if defined(__x86_64__) || defined(_M_X64)
    if (cpu::has_avx2()) {
        backends.push_back(simd::kacs_walk_avx2);
    }
    if (cpu::has_avx512_core()) {
        backends.push_back(simd::kacs_walk_avx512);
    }
#endif
    for (size_t dim :
         {64U,
          96U,
          128U,
          192U,
          224U,
          256U,
          288U,
          320U,
          544U,
          576U,
          960U,
          1024U,
          1056U,
          1088U,
          4128U,
          4160U,
          65504U,
          65536U}) {
        for (size_t offset : {16U, 17U, 24U}) {
            SCOPED_TRACE(dim);
            SCOPED_TRACE(offset);
            std::vector<float, memory::AlignedAllocator<float, 64>> input(
                dim + offset + 1, 12345
            );
            for (size_t i = 0; i < dim; ++i) {
                input[i + offset] = std::sin(static_cast<float>(i));
            }
            auto expected = input;
            simd::kacs_walk_generic(expected.data() + offset, dim);
            for (auto backend : backends) {
                auto actual = input;
                backend(actual.data() + offset, dim);
                EXPECT_EQ(actual, expected);
            }
        }
    }
}

#if defined(__aarch64__) || defined(_M_ARM64)
TEST(FhtNeonTest, MatchesSavedScalarRotationInPlaceAndWithExtraPadding) {
    if (!cpu::has_neon()) {
        GTEST_SKIP();
    }
    for (size_t dim : {64U, 65U, 127U, 128U, 193U, 960U, 1025U, 4097U, 65536U}) {
        for (size_t extra : {0U, 32U, 64U}) {
            const size_t padded = (dim + 31) / 32 * 32 + extra;
            if (padded > 65536) {
                continue;
            }
            SCOPED_TRACE(dim);
            SCOPED_TRACE(padded);
            size_t trunc = 64;
            while (trunc * 2 <= dim) {
                trunc *= 2;
            }
            std::vector<uint8_t> flip(padded / 2);
            for (size_t i = 0; i < flip.size(); ++i) {
                flip[i] = static_cast<uint8_t>(i * 73 + i / 7);
            }
            std::vector<float> input(dim), expected(padded);
            for (size_t i = 0; i < dim; ++i) {
                input[i] = std::sin(static_cast<float>(i) * 0.13F);
            }
            simd::fht_rotate_generic(
                input.data(),
                expected.data(),
                dim,
                padded,
                trunc,
                1.0F / std::sqrt(static_cast<float>(trunc)),
                flip.data()
            );
            // Restore saved signs through the loading constructor, which also accepts
            // padding past twice the transform window that new rotators refuse.
            rotator_impl::FhtKacRotator rotator(dim, padded, rotator_impl::AllocateOnly{});
            rotator.load(reinterpret_cast<const char*>(flip.data()));
            for (size_t offset : {0U, 1U}) {
                std::vector<float> actual(padded + 2, 12345);
                std::copy(input.begin(), input.end(), actual.begin() + 1);
                rotator.rotate(actual.data() + 1, actual.data() + offset);
                // Preserving the scalar butterfly/normalization order yields identical
                // float32 results, including when the input and output overlap.
                EXPECT_EQ(
                    std::memcmp(
                        actual.data() + offset, expected.data(), padded * sizeof(float)
                    ),
                    0
                );
                EXPECT_EQ(actual.back(), 12345);
            }
            std::vector<uint8_t> saved(flip.size());
            rotator.save(reinterpret_cast<char*>(saved.data()));
            EXPECT_EQ(saved, flip);
        }
    }
    for (size_t trunc : {0U, 32U, 96U, 131072U}) {
        try {
            simd::fht_rotate_neon(nullptr, nullptr, 0, 0, trunc, 1, nullptr);
            FAIL() << "Invalid transform size must fail before accessing buffers";
        } catch (const std::invalid_argument& error) {
            EXPECT_STREQ(error.what(), "Unsupported dimension for FhtKacRotator");
        }
    }
}

TEST(NeonRotationTest, StandaloneKernelsHandleShortTails) {
    if (!cpu::has_neon()) {
        GTEST_SKIP();
    }
    for (size_t dim = 0; dim <= 33; ++dim) {
        std::vector<uint8_t> flip((dim + 7) / 8, 0xA5);
        std::vector<float> input(dim + 2, 12345);
        for (size_t i = 0; i < dim; ++i) {
            input[i + 1] = static_cast<float>(i) - 16.5F;
        }
        auto actual = input, expected = input;
        simd::flip_sign_generic(flip.data(), expected.data() + 1, dim);
        simd::flip_sign_neon(flip.data(), actual.data() + 1, dim);
        EXPECT_EQ(actual, expected);
        simd::kacs_walk_generic(expected.data() + 1, dim);
        simd::kacs_walk_neon(actual.data() + 1, dim);
        EXPECT_EQ(actual, expected);
    }
}
#endif

#if defined(__x86_64__) || defined(_M_X64)
TEST(FhtDispatchTest, AvxBackendsMatchBitwiseForCompactTails) {
    if (!cpu::has_avx2() || !cpu::has_avx512_core()) {
        GTEST_SKIP() << "AVX2 and AVX-512 are required for direct backend comparison";
    }
    using AlignedVector = std::vector<float, memory::AlignedAllocator<float, 64>>;
    for (size_t dim :
         {65U,
          97U,
          129U,
          161U,
          257U,
          289U,
          513U,
          545U,
          769U,
          801U,
          1025U,
          1057U,
          4097U,
          4129U,
          65535U}) {
        for (size_t multiple : {32U, 64U}) {
            const size_t padded = (dim + multiple - 1) / multiple * multiple;
            size_t trunc = 1;
            while (trunc * 2 <= dim) {
                trunc *= 2;
            }
            const float fac = 1.0F / std::sqrt(static_cast<float>(trunc));
            std::vector<uint8_t> flip(padded / 2 + 1);
            for (size_t i = 0; i < flip.size(); ++i) {
                flip[i] = static_cast<uint8_t>(i * 73 + 13);
            }
            for (size_t offset : {0U, 1U, 8U}) {
                SCOPED_TRACE(dim);
                SCOPED_TRACE(padded);
                SCOPED_TRACE(offset);
                AlignedVector input(dim + offset);
                AlignedVector expected(padded + offset + 1, 12345);
                AlignedVector actual(expected);
                for (size_t i = 0; i < dim; ++i) {
                    input[offset + i] = std::sin(static_cast<float>(i) * 0.13F);
                }
                simd::fht_rotate_avx2(
                    input.data() + offset,
                    expected.data() + offset,
                    dim,
                    padded,
                    trunc,
                    fac,
                    flip.data() + 1
                );
                simd::fht_rotate_avx512(
                    input.data() + offset,
                    actual.data() + offset,
                    dim,
                    padded,
                    trunc,
                    fac,
                    flip.data() + 1
                );
                EXPECT_EQ(
                    std::memcmp(
                        actual.data(), expected.data(), actual.size() * sizeof(float)
                    ),
                    0
                );
                for (size_t i = 0; i < offset; ++i) {
                    EXPECT_EQ(actual[i], 12345);
                }
                EXPECT_EQ(actual.back(), 12345);
            }
        }
    }
}
#endif

namespace {
template <typename T>
std::vector<char> rotator_state(const Rotator<T>& rotator) {
    std::vector<char> state(rotator.dump_bytes());
    rotator.save(state.data());
    return state;
}
}  // namespace

// Frozen sign flips: the top byte of each mt19937 output. These values were captured
// from the GCC 11+ libstdc++ std::uniform_int_distribution path this mapping replaced,
// so rotations from those builds are unchanged and every standard library now agrees.
TEST(FhtRotatorTest, SeededSignFlipsAreFrozen) {
    struct Golden {
        size_t dim;
        size_t padded_dim;
        uint32_t seed;
        size_t bytes;
        uint64_t fnv1a;
        std::array<uint8_t, 8> prefix;
    };
    const std::array<Golden, 4> goldens{{
        {64, 64, 0U, 32, 0x7fcf0925975a6086ULL, {140, 151, 183, 216, 154, 219, 139, 216}},
        {65, 96, 42U, 48, 0xd9e9cf1fc973e865ULL, {95, 203, 243, 46, 187, 199, 153, 152}},
        {768, 768, 7U, 384, 0xfaa17c43b69f821dULL, {19, 58, 199, 81, 112, 250, 185, 116}},
        {100,
         128,
         123456789U,
         64,
         0xe503af8f3b3cd71cULL,
         {136, 253, 136, 3, 130, 185, 182, 34}},
    }};
    for (const Golden& golden : goldens) {
        SCOPED_TRACE(golden.dim);
        std::unique_ptr<Rotator<float>> rotator(
            choose_rotator<float>(
                golden.dim, RotatorType::FhtKacRotator, golden.padded_dim, golden.seed
            )
        );
        const std::vector<char> state = rotator_state(*rotator);
        ASSERT_EQ(state.size(), golden.bytes);
        uint64_t hash = 14695981039346656037ULL;
        for (char byte : state) {
            hash ^= static_cast<uint8_t>(byte);
            hash *= 1099511628211ULL;
        }
        EXPECT_EQ(hash, golden.fnv1a);
        for (size_t i = 0; i < golden.prefix.size(); ++i) {
            EXPECT_EQ(static_cast<uint8_t>(state[i]), golden.prefix[i]) << "byte " << i;
        }
    }
}

TEST(MatrixRotatorFactoryTest, SeedReproducesTheMatrix) {
    const size_t dim = 48;
    auto make = [&](uint32_t seed) {
        return std::unique_ptr<Rotator<float>>(
            choose_rotator<float>(dim, RotatorType::MatrixRotator, 0, seed)
        );
    };
    const std::vector<char> first = rotator_state(*make(42));
    EXPECT_EQ(rotator_state(*make(42)), first);
    EXPECT_NE(rotator_state(*make(43)), first);

    rotator_impl::MatrixRotator<float> direct(dim, dim, 42);
    EXPECT_EQ(rotator_state(direct), first);
}

// An unadjusted Householder Q has a fixed determinant and a negative first entry. A
// Haar-distributed matrix takes either sign of both, so over 64 seeds each sign must
// occur; a correct rotator fails this only with probability about 2^-62.
TEST(MatrixRotatorFactoryTest, SeededMatricesTakeBothSignsAsHaarRequires) {
    constexpr size_t kDim = 3;
    constexpr uint32_t kSeeds = 64;
    uint32_t negative_first = 0;
    uint32_t negative_det = 0;
    for (uint32_t seed = 0; seed < kSeeds; ++seed) {
        const rotator_impl::MatrixRotator<float> rotator(kDim, kDim, seed);
        std::array<float, kDim * kDim> m{};
        ASSERT_EQ(rotator.dump_bytes(), sizeof(m));
        rotator.save(reinterpret_cast<char*>(m.data()));
        const double det = (static_cast<double>(m[0]) * m[4] * m[8]) +
                           (static_cast<double>(m[1]) * m[5] * m[6]) +
                           (static_cast<double>(m[2]) * m[3] * m[7]) -
                           (static_cast<double>(m[2]) * m[4] * m[6]) -
                           (static_cast<double>(m[1]) * m[3] * m[8]) -
                           (static_cast<double>(m[0]) * m[5] * m[7]);
        ASSERT_NEAR(std::abs(det), 1.0, 1e-5) << "seed " << seed;
        negative_first += m[0] < 0 ? 1U : 0U;
        negative_det += det < 0 ? 1U : 0U;
    }
    EXPECT_GT(negative_first, 0U);
    EXPECT_LT(negative_first, kSeeds);
    EXPECT_GT(negative_det, 0U);
    EXPECT_LT(negative_det, kSeeds);
}

TEST(MatrixRotatorFactoryTest, DoublePreservesNormAndRejectsFloatOnlyRotation) {
    const size_t dim = 64;
    std::unique_ptr<Rotator<double>> rotator(
        choose_rotator<double>(dim, RotatorType::MatrixRotator)
    );
    ASSERT_NE(rotator, nullptr);
    std::vector<double> input(dim), output(rotator->size());
    double expected = 0;
    for (size_t i = 0; i < dim; ++i) {
        input[i] = static_cast<double>(i % 7) - 3;
        expected += input[i] * input[i];
    }
    rotator->rotate(input.data(), output.data());
    double actual = 0;
    for (double x : output) {
        actual += x * x;
    }
    EXPECT_NEAR(actual, expected, 1e-10 * expected);
    try {
        std::unique_ptr<Rotator<double>> unsupported(
            choose_rotator<double>(dim, RotatorType::FhtKacRotator)
        );
        FAIL() << "double FHT must be rejected";
    } catch (const std::invalid_argument& error) {
        EXPECT_STREQ(error.what(), "FhtKacRotator only supports float");
    }
}

namespace {

uint64_t fnv1a(const void* data, size_t size) {
    uint64_t hash = 14695981039346656037ULL;
    for (size_t i = 0; i < size; ++i) {
        hash ^= static_cast<const uint8_t*>(data)[i];
        hash *= 1099511628211ULL;
    }
    return hash;
}

// FHT/block rotation written from docs/formats.md (rotator method 3), independently of
// the library kernels. Butterflies, scaling and gathers follow the specified order, so
// every backend must match it bit for bit.
std::vector<float> fht_block_reference(
    const float* input, size_t dim, size_t padded, const uint8_t* flip
) {
    size_t stride = (padded * 618034 / 1000000) | 1U;
    while (std::gcd(stride, padded) != 1) {
        stride += 2;
    }
    std::vector<float> x(padded, 0.0F), next(padded);
    std::copy(input, input + dim, x.begin());
    for (size_t round = 0; round < 3; ++round) {
        for (size_t i = 0; i < padded; ++i) {
            if ((flip[(round * padded / 8) + (i / 8)] >> (i % 8)) & 1U) {
                x[i] = -x[i];
            }
        }
        size_t offset = 0;
        for (size_t block = 65536; block >= 32; block /= 2) {
            if ((padded & block) == 0) {
                continue;
            }
            for (size_t width = 1; width < block; width *= 2) {
                for (size_t start = 0; start < block; start += 2 * width) {
                    for (size_t i = 0; i < width; ++i) {
                        float& a = x[offset + start + i];
                        float& b = x[offset + start + i + width];
                        const float sum = a + b, difference = a - b;
                        a = sum;
                        b = difference;
                    }
                }
            }
            const float factor = 1.0F / std::sqrt(static_cast<float>(block));
            for (size_t i = 0; i < block; ++i) {
                x[offset + i] *= factor;
            }
            offset += block;
        }
        if (round < 2) {
            for (size_t i = 0; i < padded; ++i) {
                next[i] = x[(i * stride) % padded];
            }
            x.swap(next);
        }
    }
    return x;
}

std::vector<decltype(&simd::fht_block_rotate_generic)> fht_block_backends() {
    std::vector<decltype(&simd::fht_block_rotate_generic)> backends{
        simd::fht_block_rotate_generic};
#if defined(__x86_64__) || defined(_M_X64)
    if (cpu::has_avx2()) {
        backends.push_back(simd::fht_block_rotate_avx2);
    }
    if (cpu::has_avx512_core()) {
        backends.push_back(simd::fht_block_rotate_avx512);
    }
#endif
#if defined(__aarch64__) || defined(_M_ARM64)
    if (cpu::has_neon()) {
        backends.push_back(simd::fht_block_rotate_neon);
    }
#endif
    return backends;
}

}  // namespace

// Hashes computed with an independent NumPy implementation of docs/formats.md: the seed-42
// sign bytes and the rotation of an exactly representable input.
TEST(FhtBlockRotatorTest, MatchesFrozenReferenceRotations) {
    struct Golden {
        size_t dim;
        size_t padded_dim;
        uint64_t signs_fnv1a;
        uint64_t output_fnv1a;
    };
    const std::array<Golden, 7> goldens{{
        {64, 64, 0x8ba4eb7f7055982aULL, 0x488ec0290379df2bULL},
        {70, 96, 0x584aff693e8ee659ULL, 0x10d3c24a22c179afULL},
        {100, 128, 0xd9e9cf1fc973e865ULL, 0xdeda25ddb5b683b2ULL},
        {420, 448, 0x2c24fb3011267d87ULL, 0xbe470390b9940196ULL},
        {768, 768, 0xf7d277f7e5c21ce6ULL, 0x607b52d7846081a8ULL},
        {1000, 1024, 0x31d5343b7828f931ULL, 0xb086297bc1b7caf3ULL},
        {3000, 3008, 0x58a2a35911979959ULL, 0x66b0fd1c57026f78ULL},
    }};
    for (const Golden& golden : goldens) {
        SCOPED_TRACE(golden.dim);
        rotator_impl::FhtBlockRotator rotator(golden.dim, golden.padded_dim, 42);
        const std::vector<char> state = rotator_state(rotator);
        ASSERT_EQ(state.size(), 3 * golden.padded_dim / 8);
        EXPECT_EQ(fnv1a(state.data(), state.size()), golden.signs_fnv1a);
        std::vector<float> input(golden.dim), output(golden.padded_dim);
        for (size_t i = 0; i < golden.dim; ++i) {
            input[i] = static_cast<float>(static_cast<int>((i * 37) % 101) - 50) / 16.0F;
        }
        rotator.rotate(input.data(), output.data());
        EXPECT_EQ(fnv1a(output.data(), sizeof(float) * output.size()), golden.output_fnv1a);
    }
}

TEST(FhtBlockDispatchTest, BackendsMatchScalarReferenceBitwise) {
    const auto backends = fht_block_backends();
    for (size_t dim :
         {64U,  65U,   95U,   96U,   100U,  127U,  128U,  129U,   420U,   768U,
          960U, 1000U, 1024U, 1056U, 2049U, 3000U, 4095U, 16385U, 65504U, 65536U}) {
        SCOPED_TRACE(dim);
        for (size_t multiple : {32U, 64U}) {
            const size_t padded = (dim + multiple - 1) / multiple * multiple;
            if (padded > 65536) {
                continue;
            }
            SCOPED_TRACE(padded);
            const size_t stride = rotator_impl::FhtBlockRotator::permutation_stride(padded);
            std::vector<uint8_t> flip(3 * padded / 8);
            for (size_t i = 0; i < flip.size(); ++i) {
                flip[i] = static_cast<uint8_t>(i * 73 + 13);
            }
            // Offset by one float so that no buffer is 32-byte aligned.
            std::vector<float> data(dim + 1);
            for (size_t i = 0; i < dim; ++i) {
                data[i + 1] = std::sin(static_cast<float>(i) * 0.13F);
            }
            const std::vector<float> expected =
                fht_block_reference(data.data() + 1, dim, padded, flip.data());
            std::vector<float> scratch(padded + 1);
            for (auto backend : backends) {
                std::vector<float> actual(padded + 2, 12345);
                backend(
                    data.data() + 1,
                    actual.data() + 1,
                    dim,
                    padded,
                    stride,
                    flip.data(),
                    scratch.data() + 1
                );
                EXPECT_TRUE(
                    std::equal(expected.begin(), expected.end(), actual.begin() + 1)
                );
                EXPECT_EQ(actual.front(), 12345);
                EXPECT_EQ(actual.back(), 12345);
                // In place: the input occupies the start of the output.
                std::vector<float> in_place(padded + 2, 12345);
                std::copy(data.begin() + 1, data.end(), in_place.begin() + 1);
                backend(
                    in_place.data() + 1,
                    in_place.data() + 1,
                    dim,
                    padded,
                    stride,
                    flip.data(),
                    scratch.data() + 1
                );
                EXPECT_TRUE(
                    std::equal(expected.begin(), expected.end(), in_place.begin() + 1)
                );
                EXPECT_EQ(in_place.back(), 12345);
            }
            std::vector<float> dispatched(padded);
            simd::fht_block_rotate(
                data.data() + 1, dispatched.data(), dim, padded, stride, flip.data()
            );
            EXPECT_EQ(dispatched, expected);
        }
    }
}

TEST(FhtBlockRotatorTest, IsOrthonormal) {
    for (size_t padded : {64U, 96U, 448U, 960U, 1024U}) {
        SCOPED_TRACE(padded);
        rotator_impl::FhtBlockRotator rotator(padded, padded, 5);
        // Row i of rows is the image of basis vector i.
        std::vector<double> rows(padded * padded);
        std::vector<float> basis(padded, 0.0F), image(padded);
        for (size_t i = 0; i < padded; ++i) {
            basis[i] = 1.0F;
            rotator.rotate(basis.data(), image.data());
            basis[i] = 0.0F;
            std::copy(image.begin(), image.end(), rows.begin() + (i * padded));
        }
        double max_error = 0;
        for (size_t i = 0; i < padded; ++i) {
            for (size_t j = i; j < padded; ++j) {
                double dot = 0;
                for (size_t k = 0; k < padded; ++k) {
                    dot += rows[(i * padded) + k] * rows[(j * padded) + k];
                }
                max_error = std::max(max_error, std::abs(dot - (i == j ? 1.0 : 0.0)));
            }
        }
        EXPECT_LT(max_error, 1e-5);
    }
}

// Every basis vector spreads like under a random rotation (largest padded * R_ij^2 about
// 26 to 31 for a Haar rotation at these sizes). FHT/Kac leaves spikes of 59 to 147 here,
// and transforms that skip mixing the blocks keep each input inside its own block.
TEST(FhtBlockRotatorTest, SpreadsEveryCoordinateOverAllBlocks) {
    for (size_t padded : {448U, 768U, 960U, 1536U}) {
        SCOPED_TRACE(padded);
        for (uint32_t seed : {1U, 2U}) {
            rotator_impl::FhtBlockRotator rotator(padded, padded, seed);
            const size_t first_block = size_t{1} << floor_log2(padded);
            std::vector<float> basis(padded, 0.0F), image(padded);
            double max_entry = 0, max_share_error = 0;
            for (size_t i = 0; i < padded; ++i) {
                basis[i] = 1.0F;
                rotator.rotate(basis.data(), image.data());
                basis[i] = 0.0F;
                double first_share = 0;
                for (size_t j = 0; j < padded; ++j) {
                    const double energy = static_cast<double>(image[j]) * image[j];
                    max_entry = std::max(max_entry, energy * static_cast<double>(padded));
                    if (j < first_block) {
                        first_share += energy;
                    }
                }
                max_share_error = std::max(
                    max_share_error,
                    std::abs(first_share - (static_cast<double>(first_block) / padded))
                );
            }
            EXPECT_LT(max_entry, 50.0);
            EXPECT_LT(max_share_error, 0.15);
        }
    }
}

TEST(FhtBlockRotatorTest, SavedRotationRoundTripsAndRejectsBadDimensions) {
    rotator_impl::FhtBlockRotator rotator(420, 448, 9);
    std::unique_ptr<Rotator<float>> loaded =
        rotator_impl::make_rotator_for_loading(420, RotatorType::FhtBlockRotator, 448);
    ASSERT_EQ(loaded->dump_bytes(), 3 * 448 / 8);
    loaded->load(rotator_state(rotator).data());
    std::vector<float> input(420), expected(448), actual(448);
    for (size_t i = 0; i < input.size(); ++i) {
        input[i] = std::cos(static_cast<float>(i));
    }
    rotator.rotate(input.data(), expected.data());
    loaded->rotate(input.data(), actual.data());
    EXPECT_EQ(actual, expected);

    rotator_impl::FhtBlockRotator copy(64, 64, 1);
    copy = rotator;
    EXPECT_EQ(copy.size(), 448U);
    copy.rotate(input.data(), actual.data());
    EXPECT_EQ(actual, expected);

    for (const auto& [dim, padded] : std::vector<std::pair<size_t, size_t>>{
             {63, 64}, {64, 48}, {65, 80}, {100, 96}, {65536, 65568}}) {
        SCOPED_TRACE(dim);
        EXPECT_THROW((rotator_impl::FhtBlockRotator(dim, padded)), std::invalid_argument);
    }
    try {
        std::unique_ptr<Rotator<double>> rejected(
            choose_rotator<double>(128, RotatorType::FhtBlockRotator)
        );
        FAIL() << "double FHT/block must be rejected";
    } catch (const std::invalid_argument& error) {
        EXPECT_STREQ(error.what(), "FhtBlockRotator only supports float");
    }
}

// Padding past twice the FHT/Kac window leaves coordinates untransformed. New rotators
// reject it; saved ones still load.
TEST(FhtRotatorTest, RejectsPaddingPastTwiceTheWindowButLoadsIt) {
    EXPECT_NO_THROW((rotator_impl::FhtKacRotator(768, 1024, 1)));
    EXPECT_NO_THROW((rotator_impl::FhtKacRotator(65, 128, 1)));
    EXPECT_THROW((rotator_impl::FhtKacRotator(768, 1056, 1)), std::invalid_argument);
    EXPECT_THROW((rotator_impl::FhtKacRotator(64, 160, 1)), std::invalid_argument);
    EXPECT_THROW(
        (std::unique_ptr<Rotator<float>>(
            choose_rotator<float>(768, RotatorType::FhtKacRotator, 2048, 1)
        )),
        std::invalid_argument
    );
    std::unique_ptr<Rotator<float>> loaded =
        rotator_impl::make_rotator_for_loading(768, RotatorType::FhtKacRotator, 2048);
    EXPECT_EQ(loaded->size(), 2048U);
}

TEST(RotatorTraitsTest, SupportedDimensionBoundaries) {
    for (const RotatorType type :
         {RotatorType::FhtKacRotator, RotatorType::FhtBlockRotator}) {
        SCOPED_TRACE(static_cast<int>(type));
        EXPECT_FALSE(supported_dim(type, 0));
        EXPECT_FALSE(supported_dim(type, 63));
        EXPECT_TRUE(supported_dim(type, 64));
        EXPECT_TRUE(supported_dim(type, 65536));
        EXPECT_FALSE(supported_dim(type, 65537));
    }
    EXPECT_FALSE(supported_dim(RotatorType::MatrixRotator, 0));
    EXPECT_TRUE(supported_dim(RotatorType::MatrixRotator, 1));
    EXPECT_TRUE(supported_dim(RotatorType::MatrixRotator, 63));
    EXPECT_TRUE(supported_dim(RotatorType::MatrixRotator, 65537));
    EXPECT_TRUE(
        supported_dim(RotatorType::MatrixRotator, std::numeric_limits<size_t>::max())
    );
    const auto unknown = static_cast<RotatorType>(3);
    EXPECT_FALSE(supported_dim(unknown, 64));
    EXPECT_FALSE(supported_dim(unknown, 1));
    EXPECT_EQ(detail::find_rotator_traits(unknown), nullptr);
    try {
        static_cast<void>(rotator_impl::padding_requirement(64, unknown));
        FAIL() << "an unknown type must be rejected";
    } catch (const std::invalid_argument& error) {
        EXPECT_STREQ(error.what(), "Invalid rotator type in padding_requirement()");
    }
}

TEST(RotatorTraitsTest, LookupsFindEachRow) {
    for (const detail::RotatorTraits& traits : detail::kRotatorTraits) {
        SCOPED_TRACE(traits.method_name);
        EXPECT_EQ(detail::find_rotator_traits(traits.type), &traits);
        EXPECT_EQ(detail::find_rotator_traits_by_blob_method(traits.blob_method), &traits);
        EXPECT_EQ(detail::find_rotator_traits_by_name(traits.method_name), &traits);
    }
    // The values docs/formats.md and rabitqlib.quant define.
    EXPECT_EQ(
        detail::find_rotator_traits_by_blob_method(1)->type, RotatorType::FhtKacRotator
    );
    EXPECT_EQ(
        detail::find_rotator_traits_by_blob_method(2)->type, RotatorType::MatrixRotator
    );
    EXPECT_EQ(
        detail::find_rotator_traits_by_blob_method(3)->type, RotatorType::FhtBlockRotator
    );
    EXPECT_EQ(detail::find_rotator_traits_by_blob_method(0), nullptr);
    EXPECT_EQ(detail::find_rotator_traits_by_blob_method(4), nullptr);
    EXPECT_EQ(detail::find_rotator_traits_by_name("fht")->type, RotatorType::FhtKacRotator);
    EXPECT_EQ(
        detail::find_rotator_traits_by_name("fht_kac")->type, RotatorType::FhtKacRotator
    );
    EXPECT_EQ(
        detail::find_rotator_traits_by_name("matrix")->type, RotatorType::MatrixRotator
    );
    EXPECT_EQ(
        detail::find_rotator_traits_by_name("fht_block")->type, RotatorType::FhtBlockRotator
    );
    EXPECT_EQ(detail::find_rotator_traits_by_name("FHT"), nullptr);
    EXPECT_EQ(detail::find_rotator_traits_by_name(""), nullptr);
    EXPECT_FALSE(
        detail::rotator_body_bytes(
            *detail::find_rotator_traits(RotatorType::MatrixRotator),
            sizeof(float),
            size_t{1} << 32,
            size_t{1} << 31
        )
            .has_value()
    );
}

// type(), dim(), padded_dim() and dump_bytes() of every rotator, created or loaded, at
// boundary dimensions; size() stays padded_dim().
TEST(RotatorTraitsTest, RotatorsReportTheirTypeAndDimensions) {
    struct Case {
        RotatorType type;
        size_t dim;
        size_t padded_dim;  // 0: the type's padding
    };
    const std::vector<Case> cases = {
        {RotatorType::FhtKacRotator, 64, 0},
        {RotatorType::FhtKacRotator, 65, 0},
        {RotatorType::FhtKacRotator, 65, 128},
        {RotatorType::FhtKacRotator, 65536, 0},
        {RotatorType::FhtBlockRotator, 64, 0},
        {RotatorType::FhtBlockRotator, 420, 0},
        {RotatorType::FhtBlockRotator, 420, 480},
        {RotatorType::FhtBlockRotator, 65536, 0},
        {RotatorType::MatrixRotator, 1, 0},
        {RotatorType::MatrixRotator, 33, 0},
        {RotatorType::MatrixRotator, 40, 64},
    };
    for (const Case& c : cases) {
        SCOPED_TRACE(::testing::Message() << static_cast<int>(c.type) << " " << c.dim);
        const detail::RotatorTraits& traits = *detail::find_rotator_traits(c.type);
        const size_t padded_dim = c.padded_dim != 0
                                      ? c.padded_dim
                                      : rotator_impl::padding_requirement(c.dim, c.type);
        EXPECT_EQ(padded_dim % traits.padding, 0U);
        const std::unique_ptr<Rotator<float>> created(
            choose_rotator<float>(c.dim, c.type, c.padded_dim, 7)
        );
        const std::unique_ptr<Rotator<float>> loaded =
            rotator_impl::make_rotator_for_loading(c.dim, c.type, c.padded_dim);
        for (const Rotator<float>* rotator : {created.get(), loaded.get()}) {
            EXPECT_EQ(rotator->type(), c.type);
            EXPECT_EQ(rotator->dim(), c.dim);
            EXPECT_EQ(rotator->padded_dim(), padded_dim);
            EXPECT_EQ(rotator->size(), padded_dim);
            EXPECT_EQ(
                rotator->dump_bytes(),
                detail::rotator_body_bytes(traits, sizeof(float), c.dim, padded_dim)
            );
        }
        if (traits.make_double != nullptr) {
            const std::unique_ptr<Rotator<double>> matrix(
                choose_rotator<double>(c.dim, c.type, c.padded_dim, 7)
            );
            EXPECT_EQ(matrix->type(), c.type);
            EXPECT_EQ(matrix->dim(), c.dim);
            EXPECT_EQ(matrix->padded_dim(), padded_dim);
            EXPECT_EQ(
                matrix->dump_bytes(),
                detail::rotator_body_bytes(traits, sizeof(double), c.dim, padded_dim)
            );
        } else {
            try {
                const std::unique_ptr<Rotator<double>> rejected(
                    choose_rotator<double>(c.dim, c.type, c.padded_dim, 7)
                );
                FAIL() << "a float-only type must reject double";
            } catch (const std::invalid_argument& error) {
                EXPECT_EQ(
                    error.what(), std::string(traits.class_name) + " only supports float"
                );
            }
        }
    }
    // Copies keep the type and dimensions.
    const rotator_impl::FhtKacRotator kac(100, 128, 3);
    rotator_impl::FhtKacRotator kac_copy(kac);
    EXPECT_EQ(kac_copy.type(), RotatorType::FhtKacRotator);
    EXPECT_EQ(kac_copy.dim(), 100U);
    EXPECT_EQ(kac_copy.padded_dim(), 128U);
    rotator_impl::MatrixRotator<double> matrix(5, 8, 3);
    const rotator_impl::MatrixRotator<double> wider(6, 16, 4);
    matrix = wider;
    EXPECT_EQ(matrix.type(), RotatorType::MatrixRotator);
    EXPECT_EQ(matrix.dim(), 6U);
    EXPECT_EQ(matrix.padded_dim(), 16U);
    EXPECT_EQ(rotator_state(matrix), rotator_state(wider));
    const rotator_impl::MatrixRotator<double> matrix_copy(wider);
    EXPECT_EQ(rotator_state(matrix_copy), rotator_state(wider));
}

// Dimensions outside the table's range are rejected with the messages of each rotator.
TEST(RotatorTraitsTest, ConstructorsRejectUnsupportedDimensions) {
    struct Case {
        size_t dim;
        size_t padded;
        const char* message;  // nullptr: the rotator's own message
    };
    const Case cases[] = {
        {63, 64, nullptr},
        {65536, 65568, nullptr},
        // Rejected by checked_padded_dimension before the constructor.
        {64, 48, "Padded rotator dimension must not be smaller than input"},
        {65, 80, "Invalid padded dimension for the rotator type"},
    };
    for (const RotatorType type :
         {RotatorType::FhtKacRotator, RotatorType::FhtBlockRotator}) {
        const std::string own = std::string("Unsupported dimension for ") +
                                detail::find_rotator_traits(type)->class_name;
        for (const Case& c : cases) {
            SCOPED_TRACE(::testing::Message() << static_cast<int>(type) << " " << c.dim);
            try {
                static_cast<void>(
                    rotator_impl::make_rotator_for_loading(c.dim, type, c.padded)
                );
                FAIL() << "unsupported dimensions must be rejected";
            } catch (const std::invalid_argument& error) {
                EXPECT_EQ(
                    error.what(), c.message != nullptr ? std::string(c.message) : own
                );
            }
        }
    }
}

// Matrix storage the vector cannot hold raises std::bad_alloc before allocating. (Release
// builds of the Eigen storage before 0.10 skipped the check and could allocate too
// little.) The third case fits in size_t bytes but exceeds libstdc++'s max_size()
// (PTRDIFF_MAX / sizeof(T)); with libc++ and the MSVC STL it is within max_size() and its
// allocation fails, also with std::bad_alloc, before any memory is touched. The last
// would overflow the seeded constructor's padded_dim x padded_dim QR matrix.
TEST(RotatorTraitsTest, UnaddressableMatrixStorageRaisesBadAlloc) {
    const size_t half = std::numeric_limits<size_t>::max() / 2;
    EXPECT_THROW(
        static_cast<void>(
            rotator_impl::make_rotator_for_loading(half, RotatorType::MatrixRotator, half)
        ),
        std::bad_alloc
    );
    EXPECT_THROW(
        (rotator_impl::MatrixRotator<double>(
            size_t{1} << 31, size_t{1} << 31, rotator_impl::AllocateOnly{}
        )),
        std::bad_alloc
    );
    EXPECT_THROW(
        (rotator_impl::MatrixRotator<double>(
            size_t{1} << 30, (size_t{1} << 31) - 1, rotator_impl::AllocateOnly{}
        )),
        std::bad_alloc
    );
    EXPECT_THROW(
        static_cast<void>(std::unique_ptr<Rotator<float>>(
            choose_rotator<float>(1, RotatorType::MatrixRotator, size_t{1} << 32, 1)
        )),
        std::bad_alloc
    );
}

// Copy assignment between rotators of different dimensions takes the source's type,
// dimensions, saved state and rotation.
TEST(RotatorTraitsTest, AssignmentCopiesTheWholeRotator) {
    auto expect_same = [](const auto& target, const auto& source) {
        EXPECT_EQ(target.type(), source.type());
        EXPECT_EQ(target.dim(), source.dim());
        EXPECT_EQ(target.padded_dim(), source.padded_dim());
        EXPECT_EQ(rotator_state(target), rotator_state(source));
        std::vector<float> input(source.dim());
        for (size_t i = 0; i < input.size(); ++i) {
            input[i] = std::sin(static_cast<float>(i));
        }
        std::vector<float> expected(source.padded_dim()), actual(source.padded_dim());
        source.rotate(input.data(), expected.data());
        target.rotate(input.data(), actual.data());
        EXPECT_EQ(actual, expected);
    };
    rotator_impl::FhtKacRotator kac(64, 64, 1);
    const rotator_impl::FhtKacRotator wider_kac(128, 160, 2);  // another trunc_dim
    kac = wider_kac;
    expect_same(kac, wider_kac);
    rotator_impl::FhtBlockRotator block(64, 64, 1);
    const rotator_impl::FhtBlockRotator wider_block(420, 448, 2);
    block = wider_block;
    expect_same(block, wider_block);
    rotator_impl::MatrixRotator<float> matrix(8, 32, 1);
    const rotator_impl::MatrixRotator<float> wider_matrix(40, 64, 2);
    matrix = wider_matrix;
    expect_same(matrix, wider_matrix);
}

TEST(RotatorTraitsTest, MatrixRotatorRejectsDimensionsItCannotHold) {
    struct Case {
        size_t dim;
        size_t padded;
        const char* message;
    };
    const Case cases[] = {
        {0, 0, "Rotator dimension must be positive"},
        {0, 32, "Rotator dimension must be positive"},
        {4, 3, "Padded rotator dimension must not be smaller than input"},
        {4, 0, "Padded rotator dimension must not be smaller than input"},
    };
    for (const Case& c : cases) {
        SCOPED_TRACE(::testing::Message() << c.dim << " " << c.padded);
        for (const bool seeded : {false, true}) {
            try {
                if (seeded) {
                    const rotator_impl::MatrixRotator<double> rotator(c.dim, c.padded, 1);
                } else {
                    const rotator_impl::MatrixRotator<float> rotator(
                        c.dim, c.padded, rotator_impl::AllocateOnly{}
                    );
                }
                FAIL() << "invalid dimensions must be rejected";
            } catch (const std::invalid_argument& error) {
                EXPECT_STREQ(error.what(), c.message);
            }
        }
    }
}

// Default construction stays non-throwing.
static_assert(std::is_nothrow_default_constructible_v<rotator_impl::FhtKacRotator>);
static_assert(std::is_nothrow_default_constructible_v<rotator_impl::MatrixRotator<float>>);
static_assert(std::is_nothrow_default_constructible_v<rotator_impl::MatrixRotator<double>>);
