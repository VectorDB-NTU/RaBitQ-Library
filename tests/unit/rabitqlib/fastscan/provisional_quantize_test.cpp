#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "rabitqlib/core/api.hpp"
#include "rabitqlib/core/metric.hpp"
#include "rabitqlib/fastscan/data_layout.hpp"
#include "rabitqlib/fastscan/encoder.hpp"
#include "rabitqlib/fastscan/estimator.hpp"
#include "rabitqlib/fastscan/pack_codes.hpp"
#include "rabitqlib/fastscan/provisional/quantize.hpp"
#include "rabitqlib/fastscan/query.hpp"

namespace rabitqlib {
namespace {
using quant::v1::Factors;

uint8_t reverse_bits(uint8_t value) {
    uint8_t reversed = 0;
    for (int bit = 0; bit < 8; ++bit) {
        if ((value >> bit) & 1) {
            reversed = static_cast<uint8_t>(reversed | (0x80 >> bit));
        }
    }
    return reversed;
}

void append_float(std::vector<uint8_t>& out, float value) {
    static_assert(sizeof(float) == 4);
    std::array<uint8_t, 4> bytes;
    std::memcpy(bytes.data(), &value, sizeof(value));  // Little-endian hosts only.
    out.insert(out.end(), bytes.begin(), bytes.end());
}

// FastScan blocks version 1 as docs/formats.md describes them, written independently of
// fastscan::pack_codes and BatchDataMap.
std::vector<uint8_t> reference_blocks(
    const std::vector<uint8_t>& bitsets, const std::vector<Factors>& factors, size_t dim
) {
    constexpr std::array<size_t, 16> kPerm = {
        0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15};
    const size_t cols = dim / 8;
    const size_t n = factors.size();
    std::vector<uint8_t> out;
    for (size_t first = 0; first < n; first += 32) {
        const auto a = [&](size_t vector, size_t group) -> unsigned {
            const size_t v = first + vector;
            return v < n ? reverse_bits(bitsets[(v * cols) + group]) : 0U;
        };
        for (size_t group = 0; group < cols; ++group) {
            std::array<uint8_t, 32> bytes{};
            for (size_t j = 0; j < 16; ++j) {
                const size_t p = kPerm[j];
                bytes[j] =
                    static_cast<uint8_t>((a(p, group) >> 4) | (a(p + 16, group) & 0xF0));
                bytes[j + 16] = static_cast<uint8_t>(
                    (a(p, group) & 0x0F) | ((a(p + 16, group) << 4) & 0xF0)
                );
            }
            out.insert(out.end(), bytes.begin(), bytes.end());
        }
        for (int field = 0; field < 3; ++field) {
            for (size_t lane = 0; lane < 32; ++lane) {
                const size_t v = first + lane;
                const Factors f = v < n ? factors[v] : Factors{};
                append_float(out, field == 0 ? f.add : field == 1 ? f.rescale : f.error);
            }
        }
    }
    return out;
}

std::vector<uint8_t> pack(
    const std::vector<uint8_t>& bitsets, const std::vector<Factors>& factors, size_t dim
) {
    const size_t blocks = (factors.size() + 31) / 32;
    std::vector<uint8_t> out(blocks * BatchDataMap<float>::data_bytes(dim) + 7, 0xA5);
    quant::provisional::pack_fastscan_blocks(
        bitsets.data(), factors.data(), factors.size(), dim, out.data()
    );
    for (size_t i = out.size() - 7; i < out.size(); ++i) {
        EXPECT_EQ(out[i], 0xA5) << "wrote past the last block";
    }
    out.resize(out.size() - 7);
    return out;
}

// The generator of tests/python/fixtures/quant/README.md.
TEST(FastScanProvisionalTest, PackMatchesGoldenBlocksAndFormatReference) {
    constexpr size_t kCount = 33;
    constexpr size_t kDim = 64;
    std::vector<uint8_t> bitsets(kCount * kDim / 8);
    std::vector<Factors> factors(kCount);
    for (size_t i = 0; i < kCount; ++i) {
        for (size_t byte = 0; byte < kDim / 8; ++byte) {
            bitsets[(i * kDim / 8) + byte] =
                static_cast<uint8_t>((i * 37 + byte * 11 + 3) % 256);
        }
        const auto row = static_cast<float>(i);
        factors[i] = {row * 0.5F, -(row + 1) * 0.25F, row / 8};
    }
    std::ifstream input(
        std::string(RABITQ_QUANT_FIXTURE_ROOT) + "/fastscan_blocks_n33_d64.bin",
        std::ios::binary
    );
    ASSERT_TRUE(input.is_open());
    const std::vector<uint8_t> golden{
        std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
    ASSERT_EQ(golden.size(), 2 * BatchDataMap<float>::data_bytes(kDim));
    EXPECT_EQ(reference_blocks(bitsets, factors, kDim), golden);
    EXPECT_EQ(pack(bitsets, factors, kDim), golden);
}

TEST(FastScanProvisionalTest, PackMatchesFormatReferenceAcrossBlocksAndTails) {
    for (size_t dim : {32U, 96U, 128U}) {
        for (size_t count : {0U, 1U, 31U, 32U, 33U, 64U, 100U}) {
            SCOPED_TRACE(::testing::Message() << dim << " " << count);
            std::vector<uint8_t> bitsets(count * dim / 8);
            std::vector<Factors> factors(count);
            uint32_t state = static_cast<uint32_t>(dim * 1000 + count);
            for (auto& byte : bitsets) {
                state = state * 1664525U + 1013904223U;
                byte = static_cast<uint8_t>(state >> 24);
            }
            for (size_t i = 0; i < count; ++i) {
                const auto row = static_cast<float>(i);
                factors[i] = {row + 0.5F, -row - 1, std::ldexp(row + 1, -3)};
            }
            EXPECT_EQ(pack(bitsets, factors, dim), reference_blocks(bitsets, factors, dim));
        }
    }
}

// Bitsets and factors taken back out of a block the library encoded pack into the same
// block, which split_batch_estdist then scores identically.
TEST(FastScanProvisionalTest, PackReproducesLibraryBatchAndItsScores) {
    constexpr size_t kDim = 96;
    constexpr size_t kCols = kDim / 8;
    std::vector<float> data(32 * kDim), centroid(kDim), values(kDim);
    for (size_t i = 0; i < data.size(); ++i) {
        data[i] = std::sin(static_cast<float>(i) * 0.31F);
    }
    for (size_t i = 0; i < kDim; ++i) {
        centroid[i] = 0.25F * std::cos(static_cast<float>(i) * 0.17F);
        values[i] = std::cos(static_cast<float>(i) * 0.53F);
    }
    for (auto metric : {METRIC_L2, METRIC_IP}) {
        for (size_t count : {17U, 32U}) {
            SCOPED_TRACE(::testing::Message() << metric << " " << count);
            std::vector<char> encoded(BatchDataMap<float>::data_bytes(kDim), 0);
            quant::quantize_one_batch(
                data.data(), centroid.data(), count, kDim, encoded.data(), metric
            );
            std::vector<uint8_t> msb_first(count * kCols);
            fastscan::unpack_codes(
                kDim,
                reinterpret_cast<const uint8_t*>(encoded.data()),
                count,
                msb_first.data()
            );
            std::vector<uint8_t> bitsets(msb_first.size());
            for (size_t i = 0; i < bitsets.size(); ++i) {
                bitsets[i] = reverse_bits(msb_first[i]);
            }
            const ConstBatchDataMap<float> map(encoded.data(), kDim);
            std::vector<Factors> factors(count);
            for (size_t lane = 0; lane < count; ++lane) {
                factors[lane] = {
                    map.f_add()[lane], map.f_rescale()[lane], map.f_error()[lane]};
            }
            const auto packed = pack(bitsets, factors, kDim);
            ASSERT_EQ(packed.size(), encoded.size());
            if (count == 32) {
                EXPECT_EQ(std::memcmp(packed.data(), encoded.data(), packed.size()), 0);
            }
            std::vector<uint8_t> unpacked(count * kCols);
            fastscan::unpack_codes(kDim, packed.data(), count, unpacked.data());
            EXPECT_EQ(unpacked, msb_first);
            const ConstBatchDataMap<float> packed_map(
                reinterpret_cast<const char*>(packed.data()), kDim
            );
            for (size_t lane = 0; lane < count; ++lane) {
                EXPECT_EQ(packed_map.f_add()[lane], map.f_add()[lane]);
                EXPECT_EQ(packed_map.f_rescale()[lane], map.f_rescale()[lane]);
                EXPECT_EQ(packed_map.f_error()[lane], map.f_error()[lane]);
            }

            SplitBatchQuery<float> query(values.data(), kDim, 0, metric, true);
            query.set_g_add(1.25F, 0.5F);
            std::array<float, 32> dist, low, ip, ref_dist, ref_low, ref_ip;
            split_batch_estdist(
                reinterpret_cast<const char*>(packed.data()),
                query,
                dist.data(),
                low.data(),
                ip.data()
            );
            split_batch_estdist(
                encoded.data(), query, ref_dist.data(), ref_low.data(), ref_ip.data()
            );
            for (size_t lane = 0; lane < count; ++lane) {
                EXPECT_EQ(dist[lane], ref_dist[lane]) << lane;
                EXPECT_EQ(low[lane], ref_low[lane]) << lane;
                EXPECT_EQ(ip[lane], ref_ip[lane]) << lane;
            }
        }
    }
}

TEST(FastScanProvisionalTest, PackRejectsDimensionsBeforeWriting) {
    std::array<uint8_t, 64> bitsets{};
    std::array<Factors, 1> factors{};
    std::vector<uint8_t> out(BatchDataMap<float>::data_bytes(512), 0xA5);
    for (size_t dim : {0U, 16U, 48U, 100U}) {
        try {
            quant::provisional::pack_fastscan_blocks(
                bitsets.data(), factors.data(), 1, dim, out.data()
            );
            ADD_FAILURE() << "Expected std::invalid_argument for " << dim;
        } catch (const std::invalid_argument& error) {
            EXPECT_STREQ(error.what(), "dim must be a positive multiple of 32");
        }
    }
    EXPECT_THROW(
        quant::provisional::pack_fastscan_blocks(
            bitsets.data(),
            factors.data(),
            1,
            std::numeric_limits<size_t>::max() / 32 * 32,
            out.data()
        ),
        std::length_error
    );
    for (uint8_t byte : out) {
        ASSERT_EQ(byte, 0xA5);
    }
}

}  // namespace
}  // namespace rabitqlib
