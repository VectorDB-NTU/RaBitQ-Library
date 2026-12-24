#include "ivf_ssd/codec.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <optional>
#include <random>
#include <string>
#include <vector>

#include "ivf_ssd/layout.hpp"
#include "ivf_ssd_test_data.hpp"
#include "rabitqlib/core/data_layout.hpp"
#include "rabitqlib/core/encoder.hpp"
#include "rabitqlib/fastscan/data_layout.hpp"
#include "rabitqlib/fastscan/pack_codes.hpp"
#include "rabitqlib/fastscan/query.hpp"
#include "rabitqlib/utils/space.hpp"

namespace rabitqlib::ivf_ssd::detail {
namespace {

using rabitq_test::distance_sqr;
using rabitq_test::dot;
using rabitq_test::metric_name;

std::vector<float> random_vector(std::mt19937& rng, size_t dim, float scale, float shift) {
    std::normal_distribution<float> normal(0.0F, 1.0F);
    std::vector<float> values(dim);
    for (float& value : values) {
        value = shift + (scale * normal(rng));
    }
    return values;
}

std::vector<float> plus(const std::vector<float>& a, const std::vector<float>& b) {
    std::vector<float> sum(a.size());
    for (size_t i = 0; i < a.size(); ++i) {
        sum[i] = a[i] + b[i];
    }
    return sum;
}

// Accumulate the reference factors in double. The residual spans all padded
// coordinates, but only the prefix contributes to the center-code product.
// add_scale bounds the terms used to set the rounding tolerance.
struct ReferenceCode {
    std::vector<int> bits;
    double add = 0;
    double rescale = 0;
    double error = 0;
    double add_scale = 0;
};

ReferenceCode reference_split_code(
    const float* point,
    const float* center,
    size_t padded_dim,
    size_t mem_dim,
    MetricType metric
) {
    ReferenceCode reference;
    reference.bits.resize(padded_dim);
    double l2_sqr = 0;
    double residual_code_ip = 0;
    double center_code_ip = 0;
    double center_code_abs = 0;
    double residual_center_ip = 0;
    double residual_center_abs = 0;
    for (size_t i = 0; i < padded_dim; ++i) {
        const float residual = point[i] - center[i];
        const int bit = residual > 0 ? 1 : 0;
        const double centered = bit - 0.5;
        reference.bits[i] = bit;
        l2_sqr += static_cast<double>(residual) * residual;
        residual_code_ip += residual * centered;
        residual_center_ip += static_cast<double>(residual) * center[i];
        residual_center_abs += std::fabs(static_cast<double>(residual) * center[i]);
        if (i < mem_dim) {
            center_code_ip += center[i] * centered;
            center_code_abs += std::fabs(center[i] * centered);
        }
    }
    if (residual_code_ip == 0) {
        residual_code_ip = std::numeric_limits<double>::infinity();
    }
    const double scale = static_cast<double>(padded_dim) / static_cast<double>(mem_dim);
    const double error = std::sqrt(l2_sqr) * static_cast<double>(1.9F) /
                         std::sqrt(static_cast<double>(mem_dim));
    if (metric == METRIC_L2) {
        reference.add = l2_sqr + (2 * l2_sqr * center_code_ip / residual_code_ip * scale);
        reference.add_scale =
            l2_sqr + (2 * l2_sqr * center_code_abs / residual_code_ip * scale);
        reference.rescale = -2 * l2_sqr / residual_code_ip * scale;
        reference.error = 2 * error;
    } else {
        reference.add =
            1 - residual_center_ip + (l2_sqr * center_code_ip / residual_code_ip * scale);
        reference.add_scale =
            1 + residual_center_abs + (l2_sqr * center_code_abs / residual_code_ip * scale);
        reference.rescale = -l2_sqr / residual_code_ip * scale;
        reference.error = error;
    }
    return reference;
}

// Prefix bytes store the first coordinate in the high bit.
std::vector<uint8_t> reference_prefix_bytes(const int* bits, size_t count) {
    std::vector<uint8_t> bytes(count / 8, 0);
    for (size_t i = 0; i < count; ++i) {
        bytes[i / 8] |= static_cast<uint8_t>(bits[i] << (7 - (i % 8)));
    }
    return bytes;
}

// Suffix words are little-endian, with coordinate j in bit 63 - j.
std::vector<uint8_t> reference_suffix_bytes(const int* bits, size_t count) {
    std::vector<uint8_t> bytes(count / 8, 0);
    for (size_t word = 0; word < count / 64; ++word) {
        uint64_t value = 0;
        for (size_t j = 0; j < 64; ++j) {
            value |= static_cast<uint64_t>(bits[(word * 64) + j]) << (63 - j);
        }
        for (size_t b = 0; b < 8; ++b) {
            bytes[(word * 8) + b] = static_cast<uint8_t>(value >> (8 * b));
        }
    }
    return bytes;
}

TEST(IvfSsdCodecTest, PrefixFactorsMatchAScalarReference) {
    std::mt19937 rng(1);
    for (const MetricType metric : {METRIC_L2, METRIC_IP}) {
        for (const size_t padded_dim : {size_t{64}, size_t{192}, size_t{768}}) {
            std::vector<size_t> mem_dims = {64, padded_dim};
            if (padded_dim >= 192) {
                mem_dims.push_back((padded_dim / 2) / 64 * 64);
            }
            for (const size_t mem_dim : mem_dims) {
                SCOPED_TRACE(
                    std::string(metric_name(metric)) + " padded_dim " +
                    std::to_string(padded_dim) + " mem_dim " + std::to_string(mem_dim)
                );
                const std::vector<float> center =
                    random_vector(rng, padded_dim, 0.5F, 0.2F);
                std::vector<int> bits(padded_dim);
                std::vector<float> residual(padded_dim);
                std::vector<float> centered(padded_dim);
                for (size_t point = 0; point < 16; ++point) {
                    const std::vector<float> x =
                        plus(center, random_vector(rng, padded_dim, 1.0F, 0.0F));
                    const PrefixFactors factors = split_code(
                        x.data(),
                        center.data(),
                        padded_dim,
                        mem_dim,
                        metric,
                        bits.data(),
                        residual.data(),
                        centered.data()
                    );
                    const ReferenceCode reference = reference_split_code(
                        x.data(), center.data(), padded_dim, mem_dim, metric
                    );
                    ASSERT_EQ(bits, reference.bits);
                    for (size_t i = 0; i < padded_dim; ++i) {
                        ASSERT_EQ(residual[i], x[i] - center[i]);
                        ASSERT_EQ(centered[i], bits[i] == 1 ? 0.5F : -0.5F);
                    }
                    EXPECT_NEAR(factors.add, reference.add, 2e-5 * reference.add_scale);
                    EXPECT_NEAR(
                        factors.rescale,
                        reference.rescale,
                        2e-5 * std::fabs(reference.rescale)
                    );
                    EXPECT_NEAR(factors.error, reference.error, 2e-5 * reference.error);
                }
            }
        }
    }
}

TEST(IvfSsdCodecTest, ZeroResidualUsesInfiniteCodeProduct) {
    std::mt19937 rng(7);
    constexpr size_t kPaddedDim = 128;
    constexpr size_t kMemDim = 64;
    const std::vector<float> center = random_vector(rng, kPaddedDim, 1.0F, 0.0F);
    std::vector<int> bits(kPaddedDim, 1);
    std::vector<float> residual(kPaddedDim);
    std::vector<float> centered(kPaddedDim);
    for (const MetricType metric : {METRIC_L2, METRIC_IP}) {
        SCOPED_TRACE(metric_name(metric));
        const PrefixFactors factors = split_code(
            center.data(),
            center.data(),
            kPaddedDim,
            kMemDim,
            metric,
            bits.data(),
            residual.data(),
            centered.data()
        );
        EXPECT_EQ(bits, std::vector<int>(kPaddedDim, 0));
        EXPECT_EQ(factors.add, metric == METRIC_L2 ? 0.0F : 1.0F);
        EXPECT_EQ(factors.rescale, 0.0F);
        EXPECT_TRUE(std::signbit(factors.rescale));
        EXPECT_EQ(factors.error, 0.0F);
    }

    // A point at its center scores the probe's own term exactly.
    const Layout layout = make_layout(kPaddedDim, kPaddedDim, 9, kMemDim, std::nullopt);
    const std::vector<float> query = random_vector(rng, kPaddedDim, 1.0F, 0.5F);
    for (const MetricType metric : {METRIC_L2, METRIC_IP}) {
        SCOPED_TRACE(metric_name(metric));
        PointEncoder encoder(layout, metric, quant::RabitqConfig{});
        std::vector<char> record(KeptRecord(layout).bytes());
        encoder.encode(
            center.data(), center.data(), center.data(), center.data(), 0, 0, record.data()
        );
        const KeptRecord kept(layout);
        ByteStorage block(layout.batch_bytes, 0);
        BatchDataMap<float> batch(block.data(), kMemDim);
        fastscan::pack_codes(
            kMemDim, KeptRecord::prefix_code(record.data()), 1, batch.bin_code()
        );
        const PrefixFactors stored = kept.factors(record.data());
        batch.f_add()[0] = stored.add;
        batch.f_rescale()[0] = stored.rescale;
        batch.f_error()[0] = stored.error;

        ProbeTerms terms;
        terms.residual_norm = static_cast<float>(
            std::sqrt(distance_sqr(query.data(), center.data(), kPaddedDim))
        );
        terms.query_centroid_ip =
            static_cast<float>(dot(query.data(), center.data(), kPaddedDim));
        PrefixQuery prefix_query;
        prefix_query.reset(query.data(), layout, metric, true);
        prefix_query.set_probe(terms);
        std::array<float, 32> estimates{};
        std::array<float, 32> lower_bounds{};
        std::array<float, 32> ips{};
        prefix_query.estimate(
            block.data(), estimates.data(), lower_bounds.data(), ips.data()
        );
        EXPECT_EQ(estimates[0], stored.add + probe_g_add(metric, terms));
        EXPECT_EQ(lower_bounds[0], estimates[0]);
    }
}

TEST(IvfSsdCodecTest, KeptRecordHoldsTheSplitCode) {
    // dim 128, 9 bits, every dimension in memory: 4 + 8 + 8 + 16 + 12 + 136 bytes.
    const Layout nine_bits = make_layout(128, 128, 9, 128, std::nullopt);
    const KeptRecord nine_bit_record(nine_bits);
    EXPECT_EQ(nine_bit_record.bytes(), 184U);
    EXPECT_EQ(nine_bit_record.prefix_bytes(), 16U);
    EXPECT_EQ(nine_bit_record.factors_offset(), 36U);
    EXPECT_EQ(nine_bit_record.payload_offset(), 48U);
    EXPECT_EQ(nine_bit_record.payload_bytes(), 136U);
    // Raw vectors keep their dim values as added.
    EXPECT_EQ(
        KeptRecord(make_layout(100, 128, 32, 128, RawType::Uint8)).payload_bytes(), 100U
    );
    EXPECT_EQ(
        KeptRecord(make_layout(100, 128, 32, 128, RawType::Float32)).payload_bytes(), 400U
    );

    std::mt19937 rng(11);
    constexpr size_t kDim = 180;
    constexpr size_t kPaddedDim = 192;
    for (const MetricType metric : {METRIC_L2, METRIC_IP}) {
        for (const size_t nbits : {2, 3, 4, 5, 6, 7, 8, 9, 32}) {
            for (const size_t mem_dim : {size_t{64}, kPaddedDim}) {
                for (const RawType raw_type : {RawType::Float32, RawType::Uint8}) {
                    if (nbits != 32 && raw_type == RawType::Uint8) {
                        continue;
                    }
                    SCOPED_TRACE(
                        std::string(metric_name(metric)) + " nbits " +
                        std::to_string(nbits) + " mem_dim " + std::to_string(mem_dim) +
                        (raw_type == RawType::Uint8 ? " uint8" : " float32")
                    );
                    const Layout layout =
                        make_layout(kDim, kPaddedDim, nbits, mem_dim, raw_type);
                    const KeptRecord kept(layout);
                    const quant::RabitqConfig config =
                        nbits < 32 ? quant::faster_config(kPaddedDim, nbits)
                                   : quant::RabitqConfig{};
                    PointEncoder encoder(layout, metric, config);

                    std::vector<float> center = random_vector(rng, kDim, 20.0F, 100.0F);
                    std::vector<float> rotated_center =
                        random_vector(rng, kPaddedDim, 0.5F, 0.1F);
                    std::vector<uint8_t> point8(kDim);
                    std::vector<float> point(kDim);
                    std::uniform_int_distribution<int> byte(0, 255);
                    for (size_t i = 0; i < kDim; ++i) {
                        point8[i] = static_cast<uint8_t>(byte(rng));
                        point[i] = static_cast<float>(point8[i]);
                    }
                    const std::vector<float> rotated =
                        plus(rotated_center, random_vector(rng, kPaddedDim, 1.0F, 0.0F));

                    std::vector<char> record(kept.bytes() + 1, '\x5a');
                    if (raw_type == RawType::Uint8) {
                        encoder.encode(
                            point8.data(),
                            rotated.data(),
                            center.data(),
                            rotated_center.data(),
                            7,
                            uint64_t{1} << 40,
                            record.data()
                        );
                    } else {
                        encoder.encode(
                            point.data(),
                            rotated.data(),
                            center.data(),
                            rotated_center.data(),
                            7,
                            uint64_t{1} << 40,
                            record.data()
                        );
                    }
                    EXPECT_EQ(record.back(), '\x5a');  // nothing past the record
                    EXPECT_EQ(KeptRecord::cluster_id(record.data()), 7U);
                    EXPECT_EQ(KeptRecord::id(record.data()), uint64_t{1} << 40);
                    EXPECT_EQ(
                        KeptRecord::order_key(record.data()),
                        order_key(point.data(), center.data(), kDim, metric)
                    );

                    std::vector<int> bits(kPaddedDim);
                    std::vector<float> residual(kPaddedDim);
                    std::vector<float> centered(kPaddedDim);
                    const PrefixFactors factors = split_code(
                        rotated.data(),
                        rotated_center.data(),
                        kPaddedDim,
                        mem_dim,
                        metric,
                        bits.data(),
                        residual.data(),
                        centered.data()
                    );
                    const std::vector<uint8_t> prefix =
                        reference_prefix_bytes(bits.data(), mem_dim);
                    EXPECT_EQ(
                        std::memcmp(
                            KeptRecord::prefix_code(record.data()),
                            prefix.data(),
                            prefix.size()
                        ),
                        0
                    );
                    const PrefixFactors stored = kept.factors(record.data());
                    EXPECT_EQ(stored.add, factors.add);
                    EXPECT_EQ(stored.rescale, factors.rescale);
                    EXPECT_EQ(stored.error, factors.error);

                    const char* payload = kept.payload(record.data());
                    if (nbits == 32) {
                        const void* source = raw_type == RawType::Uint8
                                                 ? static_cast<const void*>(point8.data())
                                                 : static_cast<const void*>(point.data());
                        EXPECT_EQ(std::memcmp(payload, source, kept.payload_bytes()), 0);
                        continue;
                    }
                    const size_t ssd_dim = kPaddedDim - mem_dim;
                    const std::vector<uint8_t> suffix =
                        reference_suffix_bytes(bits.data() + mem_dim, ssd_dim);
                    EXPECT_EQ(std::vector<uint8_t>(payload, payload + ssd_dim / 8), suffix);
                    const size_t ex_bytes =
                        ExDataMap<float>::data_bytes(kPaddedDim, nbits - 1);
                    EXPECT_EQ(kept.payload_bytes(), ssd_dim / 8 + ex_bytes);
                    std::vector<char> ex(ex_bytes);
                    quant::quantize_compact_ex_bits<float>(
                        rotated.data(),
                        rotated_center.data(),
                        kPaddedDim,
                        nbits - 1,
                        ex.data(),
                        metric,
                        config
                    );
                    EXPECT_EQ(std::memcmp(payload + ssd_dim / 8, ex.data(), ex_bytes), 0);
                }
            }
        }
    }
}

TEST(IvfSsdCodecTest, OrderKeyUsesDoubleOverOriginalDimension) {
    // 2^48 + 1 + 1 rounds to 2^48 in float; the key keeps it exactly.
    const std::array<float, 3> point = {16777216.0F, 1.0F, 1.0F};
    const std::array<float, 4> zero = {0.0F, 0.0F, 0.0F, 1e30F};
    EXPECT_EQ(order_key(point.data(), zero.data(), 3, METRIC_L2), 281474976710658.0);
    EXPECT_EQ(order_key(point.data(), point.data(), 3, METRIC_L2), 0.0);
    // Inner product orders by minus the dot product.
    EXPECT_EQ(order_key(point.data(), point.data(), 3, METRIC_IP), -281474976710658.0);
    const std::array<uint8_t, 2> bytes = {255, 3};
    const std::array<float, 2> center = {0.5F, 1.5F};
    EXPECT_EQ(order_key(bytes.data(), center.data(), 2, METRIC_L2), 64772.5);
    EXPECT_EQ(order_key(bytes.data(), center.data(), 2, METRIC_IP), -132.0);
}

TEST(IvfSsdCodecTest, MemberOrderIsKeyThenId) {
    EXPECT_TRUE(member_precedes(1.0, 9, 2.0, 1));
    EXPECT_FALSE(member_precedes(2.0, 1, 1.0, 9));
    EXPECT_TRUE(member_precedes(1.0, 1, 1.0, 2));
    EXPECT_FALSE(member_precedes(1.0, 2, 1.0, 1));
    EXPECT_FALSE(member_precedes(1.0, 1, 1.0, 1));
    EXPECT_TRUE(member_precedes(-0.0, 1, 0.0, 2));
}

// The FastScan blocks of encoded points, packed as save packs them.
struct EncodedCluster {
    std::vector<std::vector<float>> points;
    std::vector<std::vector<char>> records;
    ByteStorage blocks;
};

EncodedCluster encode_cluster(
    const Layout& layout,
    MetricType metric,
    const std::vector<float>& center,
    size_t num_points,
    std::mt19937& rng
) {
    EncodedCluster cluster;
    PointEncoder encoder(layout, metric, quant::RabitqConfig{});
    const KeptRecord kept(layout);
    for (size_t i = 0; i < num_points; ++i) {
        cluster.points.push_back(
            plus(center, random_vector(rng, layout.padded_dim, 1.0F, 0.0F))
        );
        cluster.records.emplace_back(kept.bytes());
        encoder.encode(
            cluster.points.back().data(),
            cluster.points.back().data(),
            center.data(),
            center.data(),
            0,
            i,
            cluster.records.back().data()
        );
    }
    const size_t blocks = num_blocks(num_points);
    cluster.blocks.assign(blocks * layout.batch_bytes, 0);
    std::vector<uint8_t> codes(kept.prefix_bytes() * 32);
    for (size_t b = 0; b < blocks; ++b) {
        const size_t first = b * 32;
        const size_t count = std::min<size_t>(32, num_points - first);
        BatchDataMap<float> batch(
            cluster.blocks.data() + (b * layout.batch_bytes), layout.mem_dim
        );
        for (size_t i = 0; i < count; ++i) {
            const char* record = cluster.records[first + i].data();
            std::memcpy(
                codes.data() + (i * kept.prefix_bytes()),
                KeptRecord::prefix_code(record),
                kept.prefix_bytes()
            );
            const PrefixFactors factors = kept.factors(record);
            batch.f_add()[i] = factors.add;
            batch.f_rescale()[i] = factors.rescale;
            batch.f_error()[i] = factors.error;
        }
        fastscan::pack_codes(layout.mem_dim, codes.data(), count, batch.bin_code());
    }
    return cluster;
}

ProbeTerms exact_terms(const std::vector<float>& query, const std::vector<float>& center) {
    ProbeTerms terms;
    terms.residual_norm = static_cast<float>(
        std::sqrt(distance_sqr(query.data(), center.data(), query.size()))
    );
    terms.query_centroid_ip =
        static_cast<float>(dot(query.data(), center.data(), query.size()));
    return terms;
}

TEST(IvfSsdCodecTest, BatchEstimateMatchesScalarFormula) {
    std::mt19937 rng(42);
    constexpr size_t kPaddedDim = 256;
    constexpr size_t kNumPoints = 45;  // a full block and a short one
    for (const MetricType metric : {METRIC_L2, METRIC_IP}) {
        for (const size_t mem_dim : {size_t{128}, kPaddedDim}) {
            const Layout layout =
                make_layout(kPaddedDim, kPaddedDim, 9, mem_dim, std::nullopt);
            const std::vector<float> center = random_vector(rng, kPaddedDim, 0.5F, 0.3F);
            const EncodedCluster cluster =
                encode_cluster(layout, metric, center, kNumPoints, rng);
            const std::vector<float> query = random_vector(rng, kPaddedDim, 1.0F, 0.2F);
            const ProbeTerms terms = exact_terms(query, center);
            const KeptRecord kept(layout);
            for (const bool high_accuracy : {false, true}) {
                SCOPED_TRACE(
                    std::string(metric_name(metric)) + " mem_dim " +
                    std::to_string(mem_dim) + (high_accuracy ? " HACC" : " 8-bit LUT")
                );
                PrefixQuery prefix_query;
                prefix_query.reset(query.data(), layout, metric, high_accuracy);
                prefix_query.set_probe(terms);
                const SplitBatchQuery<float>& batch_query = prefix_query.batch_query();
                // The one-bit correction covers the in-memory dimensions only.
                EXPECT_EQ(
                    batch_query.g_k1xsumq(),
                    std::accumulate(
                        query.begin(),
                        query.begin() + static_cast<std::ptrdiff_t>(mem_dim),
                        0.0F
                    ) * fastscan::detail::code_center(1)
                );
                const float g_add = probe_g_add(metric, terms);
                EXPECT_EQ(batch_query.g_add(), g_add);
                EXPECT_EQ(batch_query.g_error(), terms.residual_norm);

                // Each lookup-table entry sums 4 coordinates and is rounded to delta / 2.
                double query_abs = 0;
                double k1xsumq = 0;
                for (size_t i = 0; i < mem_dim; ++i) {
                    query_abs += std::fabs(query[i]);
                    k1xsumq -= 0.5 * query[i];
                }
                const double lut_bound =
                    (static_cast<double>(mem_dim) / 4) * (batch_query.delta() / 2) * 1.001 +
                    1e-5 * query_abs;
                std::array<float, 32> estimates{};
                std::array<float, 32> lower_bounds{};
                std::array<float, 32> ips{};
                for (size_t b = 0; b < num_blocks(kNumPoints); ++b) {
                    prefix_query.estimate(
                        cluster.blocks.data() + (b * layout.batch_bytes),
                        estimates.data(),
                        lower_bounds.data(),
                        ips.data()
                    );
                    for (size_t lane = 0; lane < 32 && b * 32 + lane < kNumPoints; ++lane) {
                        const size_t point = (b * 32) + lane;
                        const PrefixFactors f = kept.factors(cluster.records[point].data());
                        std::vector<int> bits(kPaddedDim);
                        std::vector<float> residual(kPaddedDim);
                        std::vector<float> centered(kPaddedDim);
                        static_cast<void>(split_code(
                            cluster.points[point].data(),
                            center.data(),
                            kPaddedDim,
                            mem_dim,
                            metric,
                            bits.data(),
                            residual.data(),
                            centered.data()
                        ));
                        double exact_ip = 0;
                        for (size_t i = 0; i < mem_dim; ++i) {
                            exact_ip += bits[i] == 1 ? query[i] : 0.0;
                        }
                        ASSERT_NEAR(ips[lane], exact_ip, lut_bound);
                        const double term = static_cast<double>(f.rescale) *
                                            (ips[lane] + batch_query.g_k1xsumq());
                        const double formula = static_cast<double>(f.add) + g_add + term;
                        const double slack =
                            2e-6 * (std::fabs(f.add) + std::fabs(g_add) + std::fabs(term)) +
                            1e-6;
                        EXPECT_NEAR(estimates[lane], formula, slack);
                        EXPECT_NEAR(
                            lower_bounds[lane],
                            static_cast<double>(estimates[lane]) -
                                static_cast<double>(f.error) * terms.residual_norm,
                            slack
                        );
                        // Allow for lookup-table rounding in the prefix product.
                        const double exact_estimate = static_cast<double>(f.add) + g_add +
                                                      f.rescale * (exact_ip + k1xsumq);
                        EXPECT_NEAR(
                            estimates[lane],
                            exact_estimate,
                            std::fabs(f.rescale) * lut_bound + slack
                        );
                    }
                }
            }
        }
    }
}

TEST(IvfSsdCodecTest, RefineUsesFullDimensionCorrection) {
    std::mt19937 rng(5);
    constexpr size_t kPaddedDim = 256;
    constexpr size_t kMemDim = 128;
    for (const MetricType metric : {METRIC_L2, METRIC_IP}) {
        for (const size_t nbits : {size_t{4}, size_t{9}}) {
            SCOPED_TRACE(
                std::string(metric_name(metric)) + " nbits " + std::to_string(nbits)
            );
            const Layout layout =
                make_layout(kPaddedDim, kPaddedDim, nbits, kMemDim, std::nullopt);
            const size_t ex_bits = nbits - 1;
            const std::vector<float> center = random_vector(rng, kPaddedDim, 0.5F, 0.0F);
            const EncodedCluster cluster = encode_cluster(layout, metric, center, 8, rng);
            // The suffix of the query sums far from zero.
            std::vector<float> query = random_vector(rng, kPaddedDim, 1.0F, 0.0F);
            for (size_t i = kMemDim; i < kPaddedDim; ++i) {
                query[i] += 1.0F;
            }
            const ProbeTerms terms = exact_terms(query, center);
            ProbeTerms other_terms = terms;
            other_terms.residual_norm += 0.5F;
            other_terms.query_centroid_ip -= 0.25F;

            PrefixQuery prefix_query;
            prefix_query.reset(query.data(), layout, metric, true);
            const float c_b = fastscan::detail::code_center(ex_bits + 1);
            double full_sum = 0;
            double suffix_sum = 0;
            double query_abs = 0;
            for (size_t i = 0; i < kPaddedDim; ++i) {
                full_sum += query[i];
                suffix_sum += i >= kMemDim ? query[i] : 0.0;
                query_abs += std::fabs(query[i]);
            }
            const KeptRecord kept(layout);
            const ex_ipfunc ip_func = select_excode_ipfunc(ex_bits);
            for (size_t point = 0; point < cluster.records.size(); ++point) {
                const char* payload = kept.payload(cluster.records[point].data());
                std::vector<int> bits(kPaddedDim);
                std::vector<float> residual(kPaddedDim);
                std::vector<float> centered(kPaddedDim);
                static_cast<void>(split_code(
                    cluster.points[point].data(),
                    center.data(),
                    kPaddedDim,
                    kMemDim,
                    metric,
                    bits.data(),
                    residual.data(),
                    centered.data()
                ));
                double prefix_ip = 0;
                double suffix_ip = 0;
                for (size_t i = 0; i < kPaddedDim; ++i) {
                    (i < kMemDim ? prefix_ip : suffix_ip) += bits[i] == 1 ? query[i] : 0.0;
                }
                const ConstExDataMap<float> ex(
                    payload + (kPaddedDim - kMemDim) / 8, kPaddedDim, ex_bits
                );
                const double ex_ip = ip_func(query.data(), ex.ex_code(), kPaddedDim);
                const auto expected = [&](const ProbeTerms& probe, double correction) {
                    return static_cast<double>(ex.f_add_ex()) + probe_g_add(metric, probe) +
                           ex.f_rescale_ex() *
                               (std::ldexp(
                                    prefix_ip + suffix_ip, static_cast<int>(ex_bits)
                                ) +
                                ex_ip + correction);
                };
                const double tolerance =
                    1e-5 *
                        (std::fabs(ex.f_add_ex()) + std::fabs(probe_g_add(metric, terms)) +
                         std::fabs(ex.f_rescale_ex()) *
                             (std::ldexp(query_abs, static_cast<int>(ex_bits)) +
                              std::fabs(ex_ip) + std::fabs(c_b) * query_abs)) +
                    1e-6;
                const float refined =
                    prefix_query.refine(payload, terms, static_cast<float>(prefix_ip));
                EXPECT_NEAR(refined, expected(terms, full_sum * c_b), tolerance);
                // The correction over the in-memory dimensions alone would be far off.
                EXPECT_GT(
                    std::fabs(refined - expected(terms, (full_sum - suffix_sum) * c_b)),
                    100 * tolerance
                );
                // The page's own probe supplies the additive term.
                const float other = prefix_query.refine(
                    payload, other_terms, static_cast<float>(prefix_ip)
                );
                EXPECT_NEAR(
                    static_cast<double>(other) - refined,
                    static_cast<double>(probe_g_add(metric, other_terms)) -
                        probe_g_add(metric, terms),
                    tolerance
                );
            }
        }
    }
}

TEST(IvfSsdCodecTest, RefinedDistanceTracksTheExactDistance) {
    std::mt19937 rng(9);
    constexpr size_t kPaddedDim = 128;
    for (const MetricType metric : {METRIC_L2, METRIC_IP}) {
        SCOPED_TRACE(metric_name(metric));
        const Layout layout = make_layout(kPaddedDim, kPaddedDim, 9, 64, std::nullopt);
        const std::vector<float> center = random_vector(rng, kPaddedDim, 0.3F, 0.1F);
        const EncodedCluster cluster = encode_cluster(layout, metric, center, 40, rng);
        const std::vector<float> query = random_vector(rng, kPaddedDim, 1.0F, 0.0F);
        const ProbeTerms terms = exact_terms(query, center);
        PrefixQuery prefix_query;
        prefix_query.reset(query.data(), layout, metric, true);
        prefix_query.set_probe(terms);
        const KeptRecord kept(layout);
        std::array<float, 32> estimates{};
        std::array<float, 32> lower_bounds{};
        std::array<float, 32> ips{};
        for (size_t point = 0; point < cluster.points.size(); ++point) {
            if (point % 32 == 0) {
                prefix_query.estimate(
                    cluster.blocks.data() + ((point / 32) * layout.batch_bytes),
                    estimates.data(),
                    lower_bounds.data(),
                    ips.data()
                );
            }
            const std::vector<float>& x = cluster.points[point];
            const double exact = metric == METRIC_L2
                                     ? distance_sqr(query.data(), x.data(), kPaddedDim)
                                     : 1 - dot(query.data(), x.data(), kPaddedDim);
            const float refined = prefix_query.refine(
                kept.payload(cluster.records[point].data()), terms, ips[point % 32]
            );
            // 8 extra bits estimate <q - c, x - c> to within a small share of its bound.
            const double bound =
                static_cast<double>(terms.residual_norm) *
                std::sqrt(distance_sqr(x.data(), center.data(), kPaddedDim));
            EXPECT_NEAR(refined, exact, 0.02 * bound);
        }
    }
}

TEST(IvfSsdCodecTest, ProbeTermsFollowTheRoutingRules) {
    // For L2, probe_terms uses the routing distance directly as the residual norm.
    for (const Routing routing : {Routing::Flat, Routing::HNSW, Routing::IRQ}) {
        const ProbeTerms terms = probe_terms(METRIC_L2, routing, 2.5F, 9.0F, 7.0F, 49.0F);
        EXPECT_EQ(terms.residual_norm, 2.5F);
        EXPECT_EQ(terms.query_centroid_ip, 0.0F);
        EXPECT_EQ(probe_g_add(METRIC_L2, terms), 6.25F);
    }

    std::mt19937 rng(3);
    constexpr size_t kDim = 256;
    for (size_t trial = 0; trial < 8; ++trial) {
        const std::vector<float> query = random_vector(rng, kDim, 1.0F, 0.1F);
        const std::vector<float> center = random_vector(rng, kDim, 0.3F + trial, 0.0F);
        const double ip = dot(query.data(), center.data(), kDim);
        const double center_sqr = dot(center.data(), center.data(), kDim);
        const double query_sqr = dot(query.data(), query.data(), kDim);
        const double residual = std::sqrt(query_sqr + center_sqr - 2 * ip);
        const auto center_sqr_norm = static_cast<float>(center_sqr);
        const auto center_norm = std::sqrt(center_sqr_norm);
        const float qnorm = query_norm(query.data(), kDim);
        EXPECT_NEAR(qnorm, std::sqrt(query_sqr), 1e-6 * std::sqrt(query_sqr));

        // Flat and HNSW return 1 - <q, u> for the unit direction u of the center.
        const auto flat_distance = static_cast<float>(1 - ip / std::sqrt(center_sqr));
        for (const Routing routing : {Routing::Flat, Routing::HNSW}) {
            const ProbeTerms terms = probe_terms(
                METRIC_IP, routing, flat_distance, qnorm, center_norm, center_sqr_norm
            );
            // Compute the inner product in float and the residual norm in double.
            EXPECT_EQ(terms.query_centroid_ip, (1.0F - flat_distance) * center_norm);
            EXPECT_EQ(
                terms.residual_norm,
                static_cast<float>(std::sqrt(
                    std::max(
                        0.0,
                        static_cast<double>(qnorm) * qnorm + center_sqr_norm -
                            2.0 * terms.query_centroid_ip
                    )
                ))
            );
            EXPECT_NEAR(
                terms.query_centroid_ip, ip, 1e-5 * std::sqrt(query_sqr * center_sqr)
            );
            EXPECT_NEAR(
                terms.residual_norm,
                residual,
                1e-5 * (std::sqrt(query_sqr) + std::sqrt(center_sqr))
            );
            EXPECT_EQ(probe_g_add(METRIC_IP, terms), -terms.query_centroid_ip);
        }

        // IRQ returns ||q / |q| - u||.
        const auto irq_distance = static_cast<float>(
            std::sqrt(std::max(0.0, 2 - 2 * ip / std::sqrt(query_sqr * center_sqr)))
        );
        const ProbeTerms terms = probe_terms(
            METRIC_IP, Routing::IRQ, irq_distance, qnorm, center_norm, center_sqr_norm
        );
        EXPECT_FLOAT_EQ(
            terms.query_centroid_ip,
            0.5F * (2.0F - irq_distance * irq_distance) * qnorm * center_norm
        );
        EXPECT_NEAR(terms.query_centroid_ip, ip, 1e-5 * std::sqrt(query_sqr * center_sqr));
        EXPECT_NEAR(
            terms.residual_norm,
            residual,
            1e-4 * (std::sqrt(query_sqr) + std::sqrt(center_sqr))
        );
    }

    // A zero center has a zero direction: distance 1 to every query, and the exact terms.
    const ProbeTerms zero_flat =
        probe_terms(METRIC_IP, Routing::Flat, 1.0F, 3.5F, 0.0F, 0.0F);
    EXPECT_EQ(zero_flat.query_centroid_ip, 0.0F);
    EXPECT_EQ(zero_flat.residual_norm, 3.5F);
    const ProbeTerms zero_irq =
        probe_terms(METRIC_IP, Routing::IRQ, 1.0F, 3.5F, 0.0F, 0.0F);
    EXPECT_EQ(zero_irq.query_centroid_ip, 0.0F);
    EXPECT_EQ(zero_irq.residual_norm, 3.5F);
    // IRQ squares center_norm. Only Flat and HNSW use center_sqr_norm.
    const ProbeTerms irq = probe_terms(METRIC_IP, Routing::IRQ, 0.1F, 3.1F, 3.0F, 9.0F);
    const ProbeTerms irq_other =
        probe_terms(METRIC_IP, Routing::IRQ, 0.1F, 3.1F, 3.0F, 9.5F);
    EXPECT_EQ(irq.query_centroid_ip, irq_other.query_centroid_ip);
    EXPECT_EQ(irq.residual_norm, irq_other.residual_norm);
    for (const Routing routing : {Routing::Flat, Routing::HNSW}) {
        const float distance = 0.1F;
        const float norm = 3.0F;
        const ProbeTerms terms =
            probe_terms(METRIC_IP, routing, distance, 3.1F, norm, 9.0F);
        EXPECT_NE(
            terms.residual_norm,
            probe_terms(METRIC_IP, routing, distance, 3.1F, norm, 9.5F).residual_norm
        );
        // Evaluating (1 - distance) * norm entirely in double changes the rounded float.
        EXPECT_EQ(terms.query_centroid_ip, (1.0F - distance) * norm);
    }
    // Clamp a negative squared residual to zero before taking the square root.
    EXPECT_EQ(
        probe_terms(METRIC_IP, Routing::Flat, 0.0F, 1.0F, 1.0F, 0.99999F).residual_norm,
        0.0F
    );
    EXPECT_EQ(
        probe_terms(METRIC_IP, Routing::IRQ, 0.0F, 1.0F, 1.0F, 1.0F).residual_norm, 0.0F
    );
}

TEST(IvfSsdCodecTest, RawDistancesAreExact) {
    std::mt19937 rng(17);
    constexpr size_t kDim = 100;  // padded to 128: the kernels read whole blocks of 16
    constexpr size_t kPaddedDim = 128;
    std::vector<float> query = random_vector(rng, kDim, 30.0F, 100.0F);
    for (const MetricType metric : {METRIC_L2, METRIC_IP}) {
        for (const RawType raw_type : {RawType::Float32, RawType::Uint8}) {
            SCOPED_TRACE(
                std::string(metric_name(metric)) +
                (raw_type == RawType::Uint8 ? " uint8" : " float32")
            );
            const Layout layout = make_layout(kDim, kPaddedDim, 32, kPaddedDim, raw_type);
            RawQuery raw_query;
            raw_query.reset(query.data(), layout, metric);
            std::uniform_int_distribution<int> byte(0, 255);
            for (size_t trial = 0; trial < 8; ++trial) {
                std::vector<float> point(kDim);
                std::vector<char> record(layout.record_bytes, 0);
                for (size_t i = 0; i < kDim; ++i) {
                    const auto value = static_cast<uint8_t>(byte(rng));
                    point[i] = static_cast<float>(value);
                    if (raw_type == RawType::Uint8) {
                        record[i] = static_cast<char>(value);
                    }
                }
                if (raw_type == RawType::Float32) {
                    std::memcpy(record.data(), point.data(), kDim * sizeof(float));
                }
                const double exact = metric == METRIC_L2
                                         ? distance_sqr(query.data(), point.data(), kDim)
                                         : 1 - dot(query.data(), point.data(), kDim);
                const double scale =
                    metric == METRIC_L2 ? exact : 1 + std::fabs(exact - 1) + 1e3;
                EXPECT_NEAR(raw_query.distance(record.data()), exact, 2e-6 * scale);
            }
        }
    }
}

}  // namespace
}  // namespace rabitqlib::ivf_ssd::detail
