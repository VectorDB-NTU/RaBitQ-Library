#include "ivf_ssd/routing.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <functional>
#include <ios>
#include <limits>
#include <memory>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "cosine.hpp"
#include "format/format2.hpp"
#include "format2_file.hpp"
#include "ivf/ivf_initializer.hpp"
#include "ivf_ssd/codec.hpp"
#include "ivf_ssd/irq.hpp"
#include "ivf_ssd/layout.hpp"
#include "ivf_ssd/persistence.hpp"
#include "ivf_ssd_test_data.hpp"
#include "rabitqlib/core/data_layout.hpp"
#include "rabitqlib/core/estimator.hpp"
#include "rabitqlib/core/types.hpp"
#include "rabitqlib/fastscan/data_layout.hpp"
#include "rabitqlib/fastscan/encoder.hpp"
#include "rabitqlib/fastscan/estimator.hpp"
#include "rabitqlib/fastscan/query.hpp"
#include "rabitqlib/index/format_error.hpp"
#include "rabitqlib/index/training.hpp"
#include "rabitqlib/utils/space.hpp"
#include "temp_file.hpp"

namespace rabitqlib::ivf_ssd::detail {
namespace {
namespace format2 = index_detail::format2;

const std::vector<uint32_t> kRoutingSections = {
    kParamsSection, kHnswRoutingSection, kIrqSizesSection, kIrqRoutingSection};

using rabitq_test::distance_sqr;
using rabitq_test::dot;
using rabitq_test::metric_name;
using rabitq_test::routing_name;

// Cosine normalization leaves zero vectors at zero.
std::vector<float> unit_vector(const float* values, size_t dim) {
    return rabitq_test::normalized_rows(std::vector<float>(values, values + dim), dim);
}

std::vector<float> gaussian_rows(std::mt19937& rng, size_t rows, size_t dim) {
    std::normal_distribution<float> normal(0.0F, 1.0F);
    std::vector<float> values(rows * dim);
    for (float& value : values) {
        value = normal(rng);
    }
    return values;
}

// Vary center norms under METRIC_IP so cosine and dot product rank them differently.
struct RoutingData {
    MetricType metric = METRIC_L2;
    size_t num_clusters = 0;
    size_t padded_dim = 0;
    std::vector<float> centers;
    std::vector<float> vectors;
    std::vector<float> center_norms;
    std::vector<float> center_sqr_norms;

    [[nodiscard]] const float* center(size_t cluster) const {
        return centers.data() + (cluster * padded_dim);
    }
    [[nodiscard]] const float* vector(size_t cluster) const {
        return vectors.data() + (cluster * padded_dim);
    }
};

RoutingData make_data(
    MetricType metric, size_t num_clusters, size_t padded_dim, uint32_t seed
) {
    std::mt19937 rng(seed);
    RoutingData data;
    data.metric = metric;
    data.num_clusters = num_clusters;
    data.padded_dim = padded_dim;
    data.centers = gaussian_rows(rng, num_clusters, padded_dim);
    if (metric == METRIC_IP) {
        std::uniform_real_distribution<float> scale(0.5F, 20.0F);
        for (size_t cluster = 0; cluster < num_clusters; ++cluster) {
            const float factor = scale(rng) / std::sqrt(static_cast<float>(padded_dim));
            for (size_t i = 0; i < padded_dim; ++i) {
                data.centers[(cluster * padded_dim) + i] *= factor;
            }
        }
    }
    data.vectors =
        make_routing_vectors(data.centers.data(), num_clusters, padded_dim, metric, 1);
    for (size_t cluster = 0; cluster < num_clusters; ++cluster) {
        const float sqr_norm = l2norm_sqr<float>(data.center(cluster), padded_dim);
        data.center_sqr_norms.push_back(sqr_norm);
        data.center_norms.push_back(std::sqrt(sqr_norm));
    }
    return data;
}

// Assign clusters round-robin and use group means as inner centroids.
InnerClustering round_robin_clustering(const RoutingData& data, size_t num_inner_clusters) {
    InnerClustering inner;
    inner.num_inner_clusters = num_inner_clusters;
    inner.centroids.assign(num_inner_clusters * data.padded_dim, 0.0F);
    inner.assignments.resize(data.num_clusters);
    std::vector<size_t> counts(num_inner_clusters, 0);
    for (size_t cluster = 0; cluster < data.num_clusters; ++cluster) {
        const size_t target = cluster % num_inner_clusters;
        inner.assignments[cluster] = static_cast<PID>(target);
        ++counts[target];
        for (size_t i = 0; i < data.padded_dim; ++i) {
            inner.centroids[(target * data.padded_dim) + i] += data.vector(cluster)[i];
        }
    }
    for (size_t target = 0; target < num_inner_clusters; ++target) {
        for (size_t i = 0; i < data.padded_dim; ++i) {
            inner.centroids[(target * data.padded_dim) + i] /=
                static_cast<float>(counts[target]);
        }
    }
    return inner;
}

InnerClustering trained_clustering(
    const RoutingData& data, size_t num_inner_clusters, uint32_t seed
) {
    rabitqkmeans::RaBitQKMeansParameters cp =
        default_training_parameters(data.metric, seed);
    cp.num_threads = 2;
    return train_inner_clustering(
        data.vectors.data(),
        data.num_clusters,
        data.padded_dim,
        num_inner_clusters,
        data.metric,
        cp
    );
}

std::unique_ptr<Router> build(
    Routing routing,
    const RoutingData& data,
    const InnerClustering* inner = nullptr,
    size_t num_threads = 1
) {
    return build_router(
        routing,
        data.metric,
        data.vectors.data(),
        data.num_clusters,
        data.padded_dim,
        inner,
        num_threads
    );
}

std::vector<Probe> route(
    const Router& router,
    const float* query,
    size_t nprobe,
    size_t inner_nprobe = std::numeric_limits<size_t>::max()
) {
    auto scratch = router.make_scratch();
    std::vector<Probe> probes;
    router.route(query, nprobe, inner_nprobe, *scratch, probes);
    return probes;
}

void expect_same_probes(
    const std::vector<Probe>& actual, const std::vector<Probe>& expected
) {
    ASSERT_EQ(actual.size(), expected.size());
    for (size_t i = 0; i < actual.size(); ++i) {
        EXPECT_EQ(actual[i].id, expected[i].id) << "probe " << i;
        EXPECT_EQ(actual[i].distance, expected[i].distance) << "probe " << i;
    }
}

void expect_nearest_first(const std::vector<Probe>& probes) {
    for (size_t i = 1; i < probes.size(); ++i) {
        EXPECT_LE(probes[i - 1].distance, probes[i].distance) << "probe " << i;
    }
}

// The placeholder keeps the section table nonempty even for Flat routing.
std::string routing_file(const Router& router, size_t padded_dim) {
    static const std::string kPlaceholder(kParamsBytes, '\0');
    std::vector<format2::SectionWrite> sections = {
        {kParamsSection,
         format2::kSectionRequired | format2::kSectionChecksummed,
         kPlaceholder.size(),
         [](format2::SectionSink& sink) {
             sink.write(kPlaceholder.data(), kPlaceholder.size());
         }},
    };
    for (auto& section : router.sections()) {
        sections.push_back(std::move(section));
    }
    format2::Header header;
    header.index_kind = format2::IndexKind::IvfSsd;
    header.dim = padded_dim;
    header.padded_dim = padded_dim;
    header.code_bits = 9;
    std::ostringstream output;
    format2::write_file(output, header, sections, "test");
    return output.str();
}

std::unique_ptr<Router> read_from(
    std::istream& input, Routing routing, const RoutingData& data, size_t num_inner_clusters
) {
    format2::Reader reader(input, format2::IndexKind::IvfSsd, kRoutingSections);
    return read_router(
        routing,
        data.metric,
        data.vectors.data(),
        data.num_clusters,
        data.padded_dim,
        num_inner_clusters,
        reader,
        input
    );
}

std::unique_ptr<Router> read_bytes(
    const std::string& bytes, Routing routing, const RoutingData& data, size_t num_inner
) {
    std::istringstream input(bytes);
    return read_from(input, routing, data, num_inner);
}

std::string section_bytes(const std::string& file, uint32_t kind) {
    std::istringstream input(file);
    format2::Reader reader(input, format2::IndexKind::IvfSsd, kRoutingSections);
    const format2::Section* section = reader.find(kind);
    if (section == nullptr) {
        throw std::runtime_error("test file has no such section");
    }
    std::string bytes(section->size, '\0');
    reader.read(*section, 0, bytes.data(), bytes.size());
    return bytes;
}

template <class Exception>
void expect_error(const std::function<void()>& call, const std::string& message) {
    try {
        call();
        ADD_FAILURE() << "expected an exception: " << message;
    } catch (const Exception& error) { EXPECT_EQ(std::string(error.what()), message); }
}

// Score each member separately against its inner centroid to check the batched
// 9-bit IRQ estimates.
std::vector<float> reference_irq_distances(
    const RoutingData& data, const InnerClustering& inner, const float* query
) {
    const size_t dim = data.padded_dim;
    const std::vector<float> unit = data.metric == METRIC_IP
                                        ? unit_vector(query, dim)
                                        : std::vector<float>(query, query + dim);
    std::vector<float> lut(dim * 4);
    std::vector<uint16_t> lut_u16(dim * 4);
    SplitBatchQuery<float> query_wrapper;
    query_wrapper.reset(
        unit.data(), dim, kIrqExBits, lut.data(), lut_u16.data(), METRIC_L2, true
    );
    ByteStorage batch(BatchDataMap<float>::data_bytes(dim));
    ByteStorage record(ExDataMap<float>::data_bytes(dim, kIrqExBits));
    std::array<float, 32> estimates{};
    std::array<float, 32> lower_bounds{};
    std::array<float, 32> ip_x0_qr{};
    std::vector<float> distances(data.num_clusters);
    for (size_t cluster = 0; cluster < data.num_clusters; ++cluster) {
        const float* centroid = inner.centroids.data() + (inner.assignments[cluster] * dim);
        std::fill(batch.begin(), batch.end(), 0);
        quant::quantize_split_batch(
            data.vector(cluster),
            centroid,
            1,
            dim,
            kIrqExBits,
            batch.data(),
            record.data(),
            METRIC_L2,
            quant::RabitqConfig{}
        );
        query_wrapper.set_g_add(std::sqrt(euclidean_sqr(unit.data(), centroid, dim)));
        split_batch_estdist(
            batch.data(),
            query_wrapper,
            dim,
            estimates.data(),
            lower_bounds.data(),
            ip_x0_qr.data(),
            true
        );
        const float estimate = split_distance_boosting(
            record.data(),
            select_excode_ipfunc(kIrqExBits),
            query_wrapper,
            dim,
            kIrqExBits,
            ip_x0_qr[0]
        );
        distances[cluster] = std::sqrt(std::max(0.0F, estimate));
    }
    return distances;
}

// The inner clusters an IRQ route scans: the inner_nprobe nearest by exact distance.
std::set<size_t> scanned_inner_clusters(
    const RoutingData& data,
    const InnerClustering& inner,
    const float* query,
    size_t inner_nprobe
) {
    const size_t dim = data.padded_dim;
    const std::vector<float> unit = data.metric == METRIC_IP
                                        ? unit_vector(query, dim)
                                        : std::vector<float>(query, query + dim);
    std::vector<std::pair<double, size_t>> order;
    for (size_t target = 0; target < inner.num_inner_clusters; ++target) {
        order.emplace_back(
            distance_sqr(unit.data(), inner.centroids.data() + (target * dim), dim), target
        );
    }
    std::sort(order.begin(), order.end());
    std::set<size_t> scanned;
    for (size_t rank = 0; rank < std::min(inner_nprobe, order.size()); ++rank) {
        scanned.insert(order[rank].second);
    }
    return scanned;
}

TEST(IvfSsdRoutingTest, RoutingVectorsAreCentersOrTheirDirections) {
    constexpr size_t kDim = 128;
    constexpr size_t kCount = 600;
    std::mt19937 rng(1);
    std::vector<float> centers = gaussian_rows(rng, kCount, kDim);
    std::fill_n(centers.begin() + (7 * kDim), kDim, 0.0F);  // a zero center

    const std::vector<float> l2 =
        make_routing_vectors(centers.data(), kCount, kDim, METRIC_L2, 3);
    ASSERT_EQ(l2.size(), centers.size());
    EXPECT_EQ(std::memcmp(l2.data(), centers.data(), centers.size() * sizeof(float)), 0);

    const std::vector<float> ip =
        make_routing_vectors(centers.data(), kCount, kDim, METRIC_IP, 3);
    ASSERT_EQ(ip.size(), centers.size());
    for (size_t cluster = 0; cluster < kCount; ++cluster) {
        const std::vector<float> unit =
            unit_vector(centers.data() + (cluster * kDim), kDim);
        EXPECT_EQ(
            std::memcmp(ip.data() + (cluster * kDim), unit.data(), kDim * sizeof(float)), 0
        ) << cluster;
    }
    EXPECT_TRUE(std::all_of(ip.begin() + (7 * kDim), ip.begin() + (8 * kDim), [](float v) {
        return v == 0;
    }));
    const std::vector<float> serial =
        make_routing_vectors(centers.data(), kCount, kDim, METRIC_IP, 1);
    EXPECT_TRUE(serial == ip);
}

TEST(IvfSsdRoutingTest, DefaultInnerClusterCountRoundsHalvesUp) {
    const std::vector<std::pair<size_t, size_t>> cases = {
        {1, 1},
        {499, 1},
        {500, 1},
        {1499, 1},
        {1500, 2},
        {2499, 2},
        {2500, 3},
        {9766, 10},
        {1000000, 1000},
    };
    for (const auto& [clusters, expected] : cases) {
        EXPECT_EQ(default_num_inner_clusters(clusters), expected) << clusters;
    }
}

TEST(IvfSsdRoutingTest, FlatL2IsExactNearestFirst) {
    RoutingData data = make_data(METRIC_L2, 200, 128, 2);
    // Two equal centers tie; the lower ID comes first.
    std::copy_n(data.center(17), data.padded_dim, data.centers.data() + (91 * 128));
    data.vectors = make_routing_vectors(data.centers.data(), 200, 128, METRIC_L2, 1);
    const auto router = build(Routing::Flat, data);
    EXPECT_EQ(router->routing(), Routing::Flat);
    EXPECT_EQ(router->num_inner_clusters(), 0U);

    std::mt19937 rng(3);
    std::vector<float> queries = gaussian_rows(rng, 20, 128);
    // The last query sits on the tied centers.
    std::copy_n(data.center(17), 128, queries.data() + (19 * 128));
    for (size_t q = 0; q < 20; ++q) {
        const float* query = queries.data() + (q * 128);
        std::vector<Probe> expected;
        for (size_t cluster = 0; cluster < 200; ++cluster) {
            expected.emplace_back(
                static_cast<PID>(cluster),
                std::sqrt(euclidean_sqr(query, data.vector(cluster), 128))
            );
        }
        std::sort(expected.begin(), expected.end(), [](const Probe& a, const Probe& b) {
            return a.distance < b.distance || (a.distance == b.distance && a.id < b.id);
        });
        for (const size_t nprobe : {1U, 7U, 200U}) {
            SCOPED_TRACE(nprobe);
            const std::vector<Probe> probes = route(*router, query, nprobe);
            expect_same_probes(
                probes,
                std::vector<Probe>(
                    expected.begin(), expected.begin() + static_cast<std::ptrdiff_t>(nprobe)
                )
            );
            for (const Probe& probe : probes) {
                const double exact =
                    std::sqrt(distance_sqr(query, data.vector(probe.id), 128));
                EXPECT_NEAR(probe.distance, exact, 1e-5 * (1.0 + exact));
            }
        }
    }
    const std::vector<Probe> tied = route(*router, queries.data() + (19 * 128), 2);
    EXPECT_EQ(tied[0].id, 17U);
    EXPECT_EQ(tied[1].id, 91U);
    EXPECT_EQ(tied[0].distance, 0.0F);
}

TEST(IvfSsdRoutingTest, HnswReturnsNearestFirst) {
    for (const MetricType metric : {METRIC_L2, METRIC_IP}) {
        SCOPED_TRACE(metric_name(metric));
        const RoutingData data = make_data(metric, 1000, 64, 4);
        const auto router = build(Routing::HNSW, data);
        EXPECT_EQ(router->routing(), Routing::HNSW);
        std::mt19937 rng(5);
        const std::vector<float> queries = gaussian_rows(rng, 16, 64);
        for (const size_t nprobe : {1U, 3U, 8U, 32U, 300U}) {
            SCOPED_TRACE(nprobe);
            for (size_t q = 0; q < 16; ++q) {
                const float* query = queries.data() + (q * 64);
                const std::vector<Probe> probes = route(*router, query, nprobe);
                ASSERT_EQ(probes.size(), nprobe);
                expect_nearest_first(probes);
                if (metric == METRIC_L2) {
                    for (const Probe& probe : probes) {
                        const double exact =
                            std::sqrt(distance_sqr(query, data.vector(probe.id), 64));
                        EXPECT_NEAR(probe.distance, exact, 1e-5 * (1.0 + exact));
                    }
                }
            }
        }
    }
}

TEST(IvfSsdRoutingTest, InnerProductRoutingRanksByCosine) {
    // For query e0, cosine favors center 0, dot product center 1 and L2 center 2.
    constexpr size_t kDim = 64;
    constexpr size_t kCount = 40;
    RoutingData data;
    data.num_clusters = kCount;
    data.padded_dim = kDim;
    std::mt19937 rng(6);
    data.centers = gaussian_rows(rng, kCount, kDim);
    for (size_t cluster = 3; cluster < kCount; ++cluster) {
        float* center = data.centers.data() + (cluster * kDim);
        center[0] = -std::fabs(center[0]) - 1.0F;
        for (size_t i = 0; i < kDim; ++i) {
            center[i] *= 0.1F;
        }
    }
    std::fill_n(data.centers.begin(), 3 * kDim, 0.0F);
    data.centers[0] = 0.01F;
    data.centers[kDim] = 100.0F / std::sqrt(2.0F);
    data.centers[kDim + 1] = 100.0F / std::sqrt(2.0F);
    data.centers[2 * kDim] = 0.9F;
    data.centers[(2 * kDim) + 2] = 0.5F;
    std::vector<float> query(kDim, 0.0F);
    query[0] = 1.0F;

    for (const MetricType metric : {METRIC_IP, METRIC_L2}) {
        SCOPED_TRACE(metric_name(metric));
        data.metric = metric;
        data.vectors = make_routing_vectors(data.centers.data(), kCount, kDim, metric, 1);
        const InnerClustering inner = round_robin_clustering(data, 4);
        for (const Routing routing : {Routing::Flat, Routing::HNSW, Routing::IRQ}) {
            SCOPED_TRACE(routing_name(routing));
            const auto router = build(routing, data, &inner);
            // Eight probes, so that the graph search (width 16) is exact here.
            const std::vector<Probe> probes = route(*router, query.data(), 8);
            EXPECT_EQ(probes[0].id, metric == METRIC_IP ? 0U : 2U);
        }
    }
}

TEST(IvfSsdRoutingTest, InnerProductTermsFollowTheCosineRule) {
    constexpr size_t kDim = 128;
    constexpr size_t kCount = 40;
    RoutingData data = make_data(METRIC_IP, kCount, kDim, 7);
    std::fill_n(data.centers.begin() + (5 * kDim), kDim, 0.0F);  // a zero center
    data.vectors = make_routing_vectors(data.centers.data(), kCount, kDim, METRIC_IP, 1);
    data.center_norms[5] = 0.0F;
    data.center_sqr_norms[5] = 0.0F;
    const auto flat = build(Routing::Flat, data);
    const auto hnsw = build(Routing::HNSW, data);

    std::mt19937 rng(8);
    std::vector<float> queries = gaussian_rows(rng, 8, kDim);
    // Near center 3, cancellation in the squared residual exposes float rounding.
    constexpr size_t kNearCenter = 8;
    const std::vector<float> noise = gaussian_rows(rng, 1, kDim);
    for (size_t i = 0; i < kDim; ++i) {
        queries.push_back(data.center(3)[i] + (1e-3F * noise[i]));
    }
    double worst_ip = 0;
    double worst_norm = 0;
    for (size_t q = 0; q <= kNearCenter; ++q) {
        const float* query = queries.data() + (q * kDim);
        const float query_length = query_norm(query, kDim);
        const std::vector<Probe> flat_probes = route(*flat, query, kCount);
        const std::vector<Probe> hnsw_probes = route(*hnsw, query, kCount);
        ASSERT_EQ(hnsw_probes.size(), kCount);
        for (const auto* probes : {&flat_probes, &hnsw_probes}) {
            const Routing routing = probes == &flat_probes ? Routing::Flat : Routing::HNSW;
            SCOPED_TRACE(routing_name(routing));
            for (const Probe& probe : *probes) {
                const size_t cluster = probe.id;
                // The routing distance is 1 - <q', u_c>, the same kernel for both.
                EXPECT_EQ(
                    probe.distance, dot_product_dis(query, data.vector(cluster), kDim)
                );
                const float norm = data.center_norms[cluster];
                const float sqr_norm = data.center_sqr_norms[cluster];
                const ProbeTerms terms = probe_terms(
                    METRIC_IP, routing, probe.distance, query_length, norm, sqr_norm
                );
                // Recover the inner product in float and combine norms in double.
                const float ip = (1.0F - probe.distance) * norm;
                const double sqr = (static_cast<double>(query_length) * query_length) +
                                   sqr_norm - (2.0 * ip);
                const auto residual = static_cast<float>(std::sqrt(std::max(0.0, sqr)));
                EXPECT_EQ(terms.query_centroid_ip, ip);
                EXPECT_EQ(terms.residual_norm, residual);
                if (cluster == 5) {
                    EXPECT_EQ(probe.distance, 1.0F);
                    EXPECT_EQ(terms.query_centroid_ip, 0.0F);
                    EXPECT_EQ(terms.residual_norm, query_length);
                    continue;
                }
                if (q == kNearCenter) {
                    continue;  // the float routing distance limits the accuracy there
                }
                const double exact_ip = dot(query, data.center(cluster), kDim);
                const double exact_norm =
                    std::sqrt(distance_sqr(query, data.center(cluster), kDim));
                const double scale = static_cast<double>(query_length) * norm;
                worst_ip = std::max(
                    worst_ip, std::fabs(terms.query_centroid_ip - exact_ip) / scale
                );
                worst_norm = std::max(
                    worst_norm, std::fabs(terms.residual_norm - exact_norm) / exact_norm
                );
            }
        }
        // HNSW finds every cluster here and scores it as Flat does.
        std::vector<Probe> sorted_hnsw = hnsw_probes;
        std::vector<Probe> sorted_flat = flat_probes;
        const auto by_id = [](const Probe& a, const Probe& b) { return a.id < b.id; };
        std::sort(sorted_hnsw.begin(), sorted_hnsw.end(), by_id);
        std::sort(sorted_flat.begin(), sorted_flat.end(), by_id);
        expect_same_probes(sorted_hnsw, sorted_flat);
    }
    EXPECT_LT(worst_ip, 1e-6);
    EXPECT_LT(worst_norm, 1e-5);
}

TEST(IvfSsdRoutingTest, IrqFullScanReturnsEveryClusterWithItsEstimate) {
    for (const MetricType metric : {METRIC_L2, METRIC_IP}) {
        SCOPED_TRACE(metric_name(metric));
        const RoutingData data = make_data(metric, 300, 192, 9);
        const InnerClustering inner = trained_clustering(data, 5, 10);
        const auto router = build(Routing::IRQ, data, &inner);
        EXPECT_EQ(router->routing(), Routing::IRQ);
        EXPECT_EQ(router->num_inner_clusters(), 5U);

        std::mt19937 rng(11);
        const std::vector<float> queries = gaussian_rows(rng, 6, 192);
        double worst = 0;
        for (size_t q = 0; q < 6; ++q) {
            const float* query = queries.data() + (q * 192);
            // With nprobe the cluster count, every member is refined and kept.
            const std::vector<Probe> probes = route(*router, query, 300, 5);
            ASSERT_EQ(probes.size(), 300U);
            expect_nearest_first(probes);
            const std::vector<float> expected = reference_irq_distances(data, inner, query);
            const std::vector<float> unit = metric == METRIC_IP
                                                ? unit_vector(query, 192)
                                                : std::vector<float>(query, query + 192);
            std::set<PID> seen;
            for (const Probe& probe : probes) {
                ASSERT_LT(probe.id, 300U);
                EXPECT_TRUE(seen.insert(probe.id).second);
                EXPECT_NEAR(
                    probe.distance, expected[probe.id], 1e-5F * (1.0F + expected[probe.id])
                );
                const double exact =
                    std::sqrt(distance_sqr(unit.data(), data.vector(probe.id), 192));
                worst = std::max(worst, std::fabs(probe.distance - exact) / exact);
            }
        }
        // Nine bits per coordinate estimate the distance closely.
        EXPECT_LT(worst, 0.005);
    }
}

TEST(IvfSsdRoutingTest, IrqScansTheInnerNprobeNearestInnerClusters) {
    for (const MetricType metric : {METRIC_L2, METRIC_IP}) {
        SCOPED_TRACE(metric_name(metric));
        const RoutingData data = make_data(metric, 240, 128, 12);
        const InnerClustering inner = round_robin_clustering(data, 6);  // 40 each
        const auto router = build(Routing::IRQ, data, &inner);
        std::mt19937 rng(13);
        const std::vector<float> queries = gaussian_rows(rng, 8, 128);
        for (size_t q = 0; q < 8; ++q) {
            const float* query = queries.data() + (q * 128);
            const std::vector<Probe> full = route(*router, query, 240, 6);
            std::vector<float> full_distance(240);
            for (const Probe& probe : full) {
                full_distance[probe.id] = probe.distance;
            }
            constexpr size_t kNprobe = 9;
            // (nprobe + 1) / 2 is the search default.
            for (const size_t inner_nprobe :
                 std::vector<size_t>{1, 2, (kNprobe + 1) / 2, 6, 100}) {
                SCOPED_TRACE(inner_nprobe);
                const std::vector<Probe> probes =
                    route(*router, query, kNprobe, inner_nprobe);
                ASSERT_EQ(probes.size(), kNprobe);
                expect_nearest_first(probes);
                const std::set<size_t> scanned =
                    scanned_inner_clusters(data, inner, query, inner_nprobe);
                std::set<PID> seen;
                for (const Probe& probe : probes) {
                    EXPECT_TRUE(seen.insert(probe.id).second);
                    EXPECT_EQ(scanned.count(inner.assignments[probe.id]), 1U) << probe.id;
                    // A refined member has the same estimate whatever else is scanned.
                    EXPECT_EQ(probe.distance, full_distance[probe.id]) << probe.id;
                }
            }
        }
    }
}

TEST(IvfSsdRoutingTest, IrqScansOnUntilItHasNprobeClusters) {
    // The nearest inner cluster has only 3 of the 10 requested centroids.
    const RoutingData data = make_data(METRIC_L2, 10, 64, 14);
    InnerClustering inner;
    inner.num_inner_clusters = 3;
    inner.assignments = {0, 0, 1, 1, 1, 2, 2, 2, 2, 2};
    std::mt19937 rng(15);
    const std::vector<float> centroids = gaussian_rows(rng, 3, 64);
    inner.centroids.assign(centroids.begin(), centroids.end());
    for (size_t i = 0; i < 64; ++i) {
        inner.centroids[64 + i] *= 0.01F;
    }
    const auto router = build(Routing::IRQ, data, &inner);
    const float* query = inner.centroids.data() + 64;
    EXPECT_EQ(route(*router, query, 3, 1).size(), 3U);
    EXPECT_EQ(route(*router, query, 10, 1).size(), 10U);
}

TEST(IvfSsdRoutingTest, IrqPassesAnEmptyNearestInnerCluster) {
    // Inner cluster 0 is empty and nearest to the query.
    const RoutingData data = make_data(METRIC_L2, 12, 64, 16);
    InnerClustering inner = round_robin_clustering(data, 3);
    for (PID& target : inner.assignments) {
        target = target == 0 ? 1 : target;
    }
    std::vector<float> query(64, 0.0F);
    std::copy_n(inner.centroids.begin(), 64, query.begin());
    const auto router = build(Routing::IRQ, data, &inner);
    EXPECT_EQ(route(*router, query.data(), 1, 1).size(), 1U);
}

TEST(IvfSsdRoutingTest, IrqHeapIgnoresEqualDistancesWhenFull) {
    NearestClusters nearest;
    nearest.reset(2);
    EXPECT_EQ(nearest.top_distance(), std::numeric_limits<float>::max());
    nearest.insert(5, 1.0F);
    EXPECT_EQ(nearest.top_distance(), std::numeric_limits<float>::max());
    nearest.insert(7, 2.0F);
    EXPECT_EQ(nearest.top_distance(), 2.0F);
    nearest.insert(3, 2.0F);  // equal to the farthest: ignored
    nearest.insert(8, 3.0F);  // farther: ignored
    nearest.insert(9, 1.5F);
    EXPECT_EQ(nearest.top_distance(), 1.5F);
    const std::vector<Probe>& sorted = nearest.sort();
    ASSERT_EQ(sorted.size(), 2U);
    EXPECT_EQ(sorted[0].id, 5U);
    EXPECT_EQ(sorted[1].id, 9U);
    nearest.reset(3);
    EXPECT_TRUE(nearest.sort().empty());

    // IRQ scans the three tied vectors in ID order. With two probes it keeps 1 and 3.
    RoutingData data = make_data(METRIC_L2, 8, 64, 17);
    for (size_t cluster : {3U, 5U}) {
        std::copy_n(data.center(1), 64, data.centers.data() + (cluster * 64));
    }
    data.vectors = make_routing_vectors(data.centers.data(), 8, 64, METRIC_L2, 1);
    const InnerClustering inner = round_robin_clustering(data, 1);
    const auto router = build(Routing::IRQ, data, &inner);
    const auto ids = [](const std::vector<Probe>& probes) {
        std::set<PID> result;
        for (const Probe& probe : probes) {
            result.insert(probe.id);
        }
        return result;
    };
    const std::vector<Probe> probes = route(*router, data.center(1), 2, 1);
    EXPECT_EQ(ids(probes), (std::set<PID>{1, 3}));
    EXPECT_EQ(probes[0].distance, probes[1].distance);
    const std::vector<Probe> three = route(*router, data.center(1), 3, 1);
    EXPECT_EQ(ids(three), (std::set<PID>{1, 3, 5}));
    EXPECT_EQ(three[2].distance, three[0].distance);
}

TEST(IvfSsdRoutingTest, TrainedInnerClusteringAssignsExactly) {
    for (const MetricType metric : {METRIC_L2, METRIC_IP}) {
        SCOPED_TRACE(metric_name(metric));
        const RoutingData data = make_data(metric, 400, 128, 27);
        rabitqkmeans::RaBitQKMeansParameters cp = default_training_parameters(metric, 28);
        cp.num_threads = 1;
        const InnerClustering inner =
            train_inner_clustering(data.vectors.data(), 400, 128, 6, metric, cp);
        ASSERT_EQ(inner.num_inner_clusters, 6U);
        ASSERT_EQ(inner.centroids.size(), 6U * 128U);
        ASSERT_EQ(inner.assignments.size(), 400U);
        for (size_t cluster = 0; cluster < 400; ++cluster) {
            // Break ties by lowest ID.
            size_t best = 0;
            double best_score = std::numeric_limits<double>::infinity();
            for (size_t target = 0; target < 6; ++target) {
                const float* centroid = inner.centroids.data() + (target * 128);
                const double score =
                    metric == METRIC_IP ? -dot(data.vector(cluster), centroid, 128)
                                        : distance_sqr(data.vector(cluster), centroid, 128);
                if (score < best_score) {
                    best_score = score;
                    best = target;
                }
            }
            EXPECT_EQ(inner.assignments[cluster], best) << cluster;
        }
        if (metric == METRIC_IP) {
            // Spherical k-means, the default for inner product.
            for (size_t target = 0; target < 6; ++target) {
                EXPECT_NEAR(
                    std::sqrt(
                        dot(inner.centroids.data() + (target * 128),
                            inner.centroids.data() + (target * 128),
                            128)
                    ),
                    1.0,
                    1e-5
                );
            }
        }
        // The same seed gives the same clustering, with any thread count.
        cp.num_threads = 4;
        const InnerClustering again =
            train_inner_clustering(data.vectors.data(), 400, 128, 6, metric, cp);
        EXPECT_TRUE(again.centroids == inner.centroids);
        EXPECT_TRUE(again.assignments == inner.assignments);
    }
    {
        // Without spherical training the centroids have different norms. This makes
        // maximum inner product and nearest L2 disagree for some routing vectors.
        const RoutingData data = make_data(METRIC_IP, 400, 128, 49);
        rabitqkmeans::RaBitQKMeansParameters cp =
            default_training_parameters(METRIC_IP, 50);
        cp.spherical = false;
        const InnerClustering inner =
            train_inner_clustering(data.vectors.data(), 400, 128, 6, METRIC_IP, cp);
        size_t differs_from_l2 = 0;
        for (size_t cluster = 0; cluster < 400; ++cluster) {
            size_t best = 0;
            size_t nearest = 0;
            double best_ip = -std::numeric_limits<double>::infinity();
            double best_l2 = std::numeric_limits<double>::infinity();
            for (size_t target = 0; target < 6; ++target) {
                const float* centroid = inner.centroids.data() + (target * 128);
                const double ip = dot(data.vector(cluster), centroid, 128);
                const double l2 = distance_sqr(data.vector(cluster), centroid, 128);
                if (ip > best_ip) {
                    best_ip = ip;
                    best = target;
                }
                if (l2 < best_l2) {
                    best_l2 = l2;
                    nearest = target;
                }
            }
            EXPECT_EQ(inner.assignments[cluster], best) << cluster;
            differs_from_l2 += best != nearest ? 1 : 0;
        }
        EXPECT_GT(differs_from_l2, 0U);
    }
    const RoutingData data = make_data(METRIC_L2, 10, 64, 29);
    const rabitqkmeans::RaBitQKMeansParameters cp =
        default_training_parameters(METRIC_L2, 1);
    EXPECT_EQ(
        train_inner_clustering(data.vectors.data(), 10, 64, 10, METRIC_L2, cp)
            .num_inner_clusters,
        10U
    );
    const InnerClustering single =
        train_inner_clustering(data.vectors.data(), 10, 64, 1, METRIC_L2, cp);
    EXPECT_TRUE(
        std::all_of(single.assignments.begin(), single.assignments.end(), [](PID id) {
            return id == 0;
        })
    );
}

TEST(IvfSsdRoutingTest, AssignmentSearchesFollowTheRouting) {
    for (const MetricType metric : {METRIC_L2, METRIC_IP}) {
        SCOPED_TRACE(metric_name(metric));
        RoutingData data = make_data(metric, 300, 128, 30);
        // Equal routing vectors tie; Flat assigns to the lower ID.
        std::copy_n(data.center(12), 128, data.centers.data() + (250 * 128));
        if (metric == METRIC_IP) {
            for (size_t i = 0; i < 128; ++i) {
                data.centers[(250 * 128) + i] *= 2.0F;  // the same direction
            }
        }
        // A zero center: under METRIC_IP it scores 1 - 0 and wins only against negative
        // inner products, while L2 would prefer it for every product below 0.5.
        std::fill_n(data.centers.begin() + (7 * 128), 128, 0.0F);
        data.vectors = make_routing_vectors(data.centers.data(), 300, 128, metric, 1);
        ASSERT_EQ(std::memcmp(data.vector(12), data.vector(250), 128 * sizeof(float)), 0);

        std::mt19937 rng(31);
        constexpr size_t kNumPoints = 500;
        std::vector<float> points = gaussian_rows(rng, kNumPoints, 128);
        std::copy_n(data.vector(250), 128, points.begin());
        // Short points, whose inner products with the unit directions stay below 0.5.
        for (size_t i = 128; i < 101 * 128; ++i) {
            points[i] *= 0.02F;
        }

        // Flat: exact in double.
        const auto flat = build(Routing::Flat, data);
        std::vector<PID> assigned(kNumPoints, kPidMax);
        flat->assign(points.data(), kNumPoints, 3, assigned.data());
        for (size_t row = 0; row < kNumPoints; ++row) {
            const float* point = points.data() + (row * 128);
            size_t best = 0;
            double best_score = std::numeric_limits<double>::infinity();
            for (size_t cluster = 0; cluster < 300; ++cluster) {
                double score = 0;
                if (metric == METRIC_IP) {
                    for (size_t i = 0; i < 128; ++i) {
                        score -= static_cast<double>(point[i]) * data.vector(cluster)[i];
                    }
                    score += 1.0;
                } else {
                    score = distance_sqr(point, data.vector(cluster), 128);
                }
                if (score < best_score) {
                    best_score = score;
                    best = cluster;
                }
            }
            EXPECT_EQ(assigned[row], best) << row;
        }
        EXPECT_EQ(assigned[0], 12U);
        // A built Flat router keeps the norms; a read one computes them per call.
        const auto read_flat = read_bytes(routing_file(*flat, 128), Routing::Flat, data, 0);
        std::vector<PID> read_assigned(kNumPoints, kPidMax);
        read_flat->assign(points.data(), kNumPoints, 2, read_assigned.data());
        EXPECT_EQ(read_assigned, assigned);

        // HNSW: the graph's nearest centroid with a window of 768.
        const auto hnsw = build(Routing::HNSW, data);
        hnsw->assign(points.data(), kNumPoints, 4, assigned.data());
        const std::string graph_bytes =
            section_bytes(routing_file(*hnsw, 128), kHnswRoutingSection);
        ivf::CentroidL2Space l2_space(128);
        ivf::CentroidIPSpace ip_space(128);
        ivf::hnswlib::SpaceInterface<float>* space = &l2_space;
        if (metric == METRIC_IP) {
            space = &ip_space;
        }
        ivf::hnswlib::HierarchicalNSW<float> graph(space, 300);
        std::istringstream stored(graph_bytes);
        graph.loadIndex(stored, graph_bytes.size(), space, 300);
        for (size_t row = 0; row < kNumPoints; ++row) {
            const auto result = graph.searchKnnWithEf(points.data() + (row * 128), 1, 768);
            ASSERT_EQ(result.size(), 1U);
            EXPECT_EQ(assigned[row], result.top().second) << row;
        }

        // IRQ: a route of one probe over every inner cluster.
        const InnerClustering inner = trained_clustering(data, 4, 32);
        const auto irq = build(Routing::IRQ, data, &inner);
        irq->assign(points.data(), kNumPoints, 3, assigned.data());
        std::vector<PID> serial(kNumPoints, kPidMax);
        irq->assign(points.data(), kNumPoints, 1, serial.data());
        EXPECT_EQ(serial, assigned);
        for (size_t row = 0; row < kNumPoints; ++row) {
            EXPECT_EQ(assigned[row], route(*irq, points.data() + (row * 128), 1, 4)[0].id)
                << row;
        }
    }
}

TEST(IvfSsdRoutingTest, RoutersRoundTripThroughTheFile) {
    for (const MetricType metric : {METRIC_L2, METRIC_IP}) {
        SCOPED_TRACE(metric_name(metric));
        const RoutingData data = make_data(metric, 260, 192, 33);
        const InnerClustering inner = trained_clustering(data, 3, 34);
        std::mt19937 rng(35);
        const std::vector<float> queries = gaussian_rows(rng, 5, 192);
        for (const Routing routing : {Routing::Flat, Routing::HNSW, Routing::IRQ}) {
            SCOPED_TRACE(routing_name(routing));
            const auto built = build(routing, data, &inner);
            const std::string file = routing_file(*built, 192);
            const size_t num_inner = routing == Routing::IRQ ? 3 : 0;
            std::unique_ptr<Router> loaded;
            if (routing == Routing::IRQ) {
                rabitq_test::TempFile path("ivf_ssd_routing_round_trip");
                {
                    std::ofstream output(path.path(), std::ios::binary);
                    output.write(file.data(), static_cast<std::streamsize>(file.size()));
                }
                std::ifstream input(path.path(), std::ios::binary);
                loaded = read_from(input, routing, data, num_inner);
            } else {
                loaded = read_bytes(file, routing, data, num_inner);
            }
            EXPECT_EQ(loaded->routing(), routing);
            EXPECT_EQ(loaded->num_inner_clusters(), num_inner);
            EXPECT_EQ(routing_file(*loaded, 192), file);
            if (routing != Routing::Flat) {
                EXPECT_EQ(loaded->memory_bytes(), built->memory_bytes());
            }
            for (size_t q = 0; q < 5; ++q) {
                const float* query = queries.data() + (q * 192);
                for (const size_t nprobe : {1U, 16U, 260U}) {
                    expect_same_probes(
                        route(*loaded, query, nprobe, 3), route(*built, query, nprobe, 3)
                    );
                }
            }
        }
    }
}

TEST(IvfSsdRoutingTest, ReadRejectsDamagedOrMismatchedRouting) {
    const RoutingData data = make_data(METRIC_L2, 60, 64, 36);
    const InnerClustering inner = trained_clustering(data, 4, 37);
    const auto irq = build(Routing::IRQ, data, &inner);
    const auto hnsw = build(Routing::HNSW, data);
    const std::string irq_file = routing_file(*irq, 64);
    const std::string hnsw_file = routing_file(*hnsw, 64);
    const std::string sizes_message =
        "IVF-SSD IRQ inner cluster sizes do not sum to the cluster count";

    rabitq_test::TempFile path("ivf_ssd_routing_damaged");
    const auto read_damaged = [&](uint32_t kind,
                                  const std::function<void(std::string&)>& damage) {
        {
            std::ofstream output(path.path(), std::ios::binary | std::ios::trunc);
            output.write(irq_file.data(), static_cast<std::streamsize>(irq_file.size()));
        }
        rabitq_test::Format2Contents contents = rabitq_test::read_format2_file(
            path.path(), format2::IndexKind::IvfSsd, kRoutingSections
        );
        damage(contents.bytes(kind));
        rabitq_test::write_format2_file(path.path(), contents);
        std::ifstream input(path.path(), std::ios::binary);
        static_cast<void>(read_from(input, Routing::IRQ, data, 4));
    };
    const auto put_u32 = [](std::string& bytes, size_t offset, uint32_t value) {
        format2::put_u32(reinterpret_cast<uint8_t*>(bytes.data() + offset), value);
    };
    const auto put_u64 = [](std::string& bytes, size_t offset, uint64_t value) {
        format2::put_u64(reinterpret_cast<uint8_t*>(bytes.data() + offset), value);
    };
    const auto get_u64 = [](const std::string& bytes, size_t offset) {
        return format2::get_u64(reinterpret_cast<const uint8_t*>(bytes.data() + offset));
    };

    // Section kIrqSizesSection: [extra bits][reserved][sizes].
    expect_error<FormatError>(
        [&] {
            read_damaged(kIrqSizesSection, [&](std::string& bytes) {
                put_u64(bytes, 8, get_u64(bytes, 8) + 1);
            });
        },
        sizes_message
    );
    expect_error<FormatError>(
        [&] {
            read_damaged(kIrqSizesSection, [&](std::string& bytes) {
                put_u64(bytes, 8, uint64_t{1} << 63);
            });
        },
        sizes_message
    );
    expect_error<FormatError>(
        [&] {
            read_damaged(kIrqSizesSection, [&](std::string& bytes) {
                // One member fewer in the first non-empty inner cluster.
                size_t offset = 8;
                while (get_u64(bytes, offset) == 0) {
                    offset += 8;
                }
                put_u64(bytes, offset, get_u64(bytes, offset) - 1);
            });
        },
        sizes_message
    );
    expect_error<FormatError>(
        [&] {
            read_damaged(kIrqSizesSection, [&](std::string& bytes) {
                put_u32(bytes, 0, 7);
            });
        },
        "IVF-SSD IRQ routing has 7 extra bits; only 8 are supported"
    );
    expect_error<FormatError>(
        [&] {
            read_damaged(kIrqSizesSection, [&](std::string& bytes) {
                put_u32(bytes, 4, 1);
            });
        },
        "IVF-SSD IRQ routing has a non-zero reserved field"
    );
    // Section kIrqRoutingSection: [inner centroids][member IDs][blocks][records].
    const size_t members_offset = 4 * 64 * sizeof(float);
    expect_error<FormatError>(
        [&] {
            read_damaged(kIrqRoutingSection, [&](std::string& bytes) {
                std::memcpy(
                    bytes.data() + members_offset + 4, bytes.data() + members_offset, 4
                );
            });
        },
        "IVF-SSD IRQ member IDs are not a permutation of the cluster IDs"
    );
    expect_error<FormatError>(
        [&] {
            read_damaged(kIrqRoutingSection, [&](std::string& bytes) {
                put_u32(bytes, members_offset, 60);
            });
        },
        "IVF-SSD IRQ member IDs are not a permutation of the cluster IDs"
    );
    expect_error<FormatError>(
        [&] {
            read_damaged(kIrqRoutingSection, [&](std::string& bytes) {
                const float nan = std::numeric_limits<float>::quiet_NaN();
                std::memcpy(bytes.data() + 8, &nan, sizeof(nan));
            });
        },
        "IVF-SSD IRQ inner centroids must be finite"
    );
    const std::string routing_bytes = section_bytes(irq_file, kIrqRoutingSection);
    expect_error<FormatError>(
        [&] {
            read_damaged(kIrqRoutingSection, [&](std::string& bytes) {
                bytes.resize(bytes.size() - 4);
            });
        },
        "IVF-SSD index file section kind 1029 has " +
            std::to_string(routing_bytes.size() - 4) + " bytes; expected " +
            std::to_string(routing_bytes.size())
    );
    // Counts that do not match the file.
    expect_error<FormatError>(
        [&] { static_cast<void>(read_bytes(irq_file, Routing::IRQ, data, 5)); },
        "IVF-SSD index file section kind 1028 has 40 bytes; expected 48"
    );
    // Routing data of other centroids.
    const RoutingData other = make_data(METRIC_L2, 60, 64, 38);
    expect_error<FormatError>(
        [&] { static_cast<void>(read_bytes(hnsw_file, Routing::HNSW, other, 0)); },
        "IVF-SSD HNSW routing graph does not hold the stored centroids"
    );
    // A damaged graph: the graph's own FormatError.
    {
        std::ofstream output(path.path(), std::ios::binary | std::ios::trunc);
        output.write(hnsw_file.data(), static_cast<std::streamsize>(hnsw_file.size()));
    }
    rabitq_test::Format2Contents contents = rabitq_test::read_format2_file(
        path.path(), format2::IndexKind::IvfSsd, kRoutingSections
    );
    contents.bytes(kHnswRoutingSection)[0] ^= 1;
    rabitq_test::write_format2_file(path.path(), contents);
    expect_error<FormatError>(
        [&] {
            std::ifstream input(path.path(), std::ios::binary);
            static_cast<void>(read_from(input, Routing::HNSW, data, 0));
        },
        "HNSW centroid layout does not match IVF dimension"
    );
    EXPECT_EQ(read_bytes(irq_file, Routing::IRQ, data, 4)->num_inner_clusters(), 4U);
}

TEST(IvfSsdRoutingTest, FlatIgnoresInnerNprobeAndZeroQueriesRoute) {
    const RoutingData data = make_data(METRIC_IP, 20, 64, 40);
    const InnerClustering inner = round_robin_clustering(data, 2);
    const auto flat = build(Routing::Flat, data);
    const auto irq = build(Routing::IRQ, data, &inner);
    const std::vector<float> query(64, 0.5F);
    // Flat ignores inner_nprobe.
    EXPECT_EQ(route(*flat, query.data(), 2, 0).size(), 2U);
    // A zero query routes too: every unit direction is at distance 1 under IRQ.
    const std::vector<float> zero(64, 0.0F);
    for (const Probe& probe : route(*irq, zero.data(), 20, 2)) {
        EXPECT_NEAR(probe.distance, 1.0F, 0.02F);
    }
}

TEST(IvfSsdRoutingTest, ConcurrentRoutesAgree) {
    const RoutingData data = make_data(METRIC_L2, 500, 128, 41);
    const InnerClustering inner = trained_clustering(data, 3, 42);
    std::mt19937 rng(43);
    const std::vector<float> queries = gaussian_rows(rng, 64, 128);
    for (const Routing routing : {Routing::Flat, Routing::HNSW, Routing::IRQ}) {
        SCOPED_TRACE(routing_name(routing));
        const auto router = build(routing, data, &inner);
        std::vector<std::vector<Probe>> serial(64);
        for (size_t q = 0; q < 64; ++q) {
            serial[q] = route(*router, queries.data() + (q * 128), 20, 2);
        }
        constexpr size_t kThreads = 4;
        std::vector<std::vector<std::vector<Probe>>> parallel(
            kThreads, std::vector<std::vector<Probe>>(64)
        );
        std::vector<std::thread> threads;
        for (size_t t = 0; t < kThreads; ++t) {
            threads.emplace_back([&, t] {
                const auto scratch = router->make_scratch();
                for (size_t round = 0; round < 3; ++round) {
                    for (size_t q = 0; q < 64; ++q) {
                        router->route(
                            queries.data() + (q * 128), 20, 2, *scratch, parallel[t][q]
                        );
                    }
                }
            });
        }
        for (auto& thread : threads) {
            thread.join();
        }
        for (size_t t = 0; t < kThreads; ++t) {
            for (size_t q = 0; q < 64; ++q) {
                expect_same_probes(parallel[t][q], serial[q]);
            }
        }
    }
}

TEST(IvfSsdRoutingTest, IrqBuildDoesNotDependOnThreadCount) {
    for (const MetricType metric : {METRIC_L2, METRIC_IP}) {
        SCOPED_TRACE(metric_name(metric));
        const RoutingData data = make_data(metric, 700, 128, 44);
        const InnerClustering inner = trained_clustering(data, 9, 45);
        const auto serial = build(Routing::IRQ, data, &inner, 1);
        const auto parallel = build(Routing::IRQ, data, &inner, 4);
        EXPECT_EQ(routing_file(*parallel, 128), routing_file(*serial, 128));
    }
}

TEST(IvfSsdRoutingTest, IrqShortBlocksHaveZeroFactors) {
    // Each inner cluster ends in a partial block. Unused lanes have zero factors
    // so uninitialized memory cannot affect the file.
    const RoutingData data = make_data(METRIC_L2, 100, 64, 48);
    const InnerClustering inner = round_robin_clustering(data, 3);
    const auto router = build(Routing::IRQ, data, &inner);
    const std::string routing =
        section_bytes(routing_file(*router, 64), kIrqRoutingSection);
    const size_t batch_bytes = BatchDataMap<float>::data_bytes(64);
    size_t block_offset = (3 * 64 * sizeof(float)) + (100 * sizeof(PID));
    for (const size_t size : {34U, 33U, 33U}) {
        const size_t blocks = (size + 31) / 32;
        const size_t used = size - ((blocks - 1) * 32);
        const size_t factors = block_offset + ((blocks - 1) * batch_bytes) + (64 * 32 / 8);
        for (size_t factor = 0; factor < 3; ++factor) {
            for (size_t lane = 0; lane < 32; ++lane) {
                uint32_t bits = 0;
                std::memcpy(
                    &bits, routing.data() + factors + (factor * 128) + (lane * 4), 4
                );
                if (lane < used) {
                    EXPECT_NE(bits, 0U) << size << " " << factor << " " << lane;
                } else {
                    EXPECT_EQ(bits, 0U) << size << " " << factor << " " << lane;
                }
            }
        }
        block_offset += blocks * batch_bytes;
    }
    EXPECT_EQ(
        block_offset + (100 * ExDataMap<float>::data_bytes(64, kIrqExBits)), routing.size()
    );
}

TEST(IvfSsdRoutingTest, MemoryBytesCountTheRoutingData) {
    const RoutingData data = make_data(METRIC_IP, 100, 128, 46);
    const InnerClustering inner = trained_clustering(data, 3, 47);
    const auto flat = build(Routing::Flat, data);
    EXPECT_EQ(
        flat->memory_bytes(), (100U * 128U * sizeof(float)) + (100U * sizeof(double))
    );
    EXPECT_EQ(
        read_bytes(routing_file(*flat, 128), Routing::Flat, data, 0)->memory_bytes(),
        100U * 128U * sizeof(float)
    );
    const auto hnsw = build(Routing::HNSW, data);
    const std::string graph = section_bytes(routing_file(*hnsw, 128), kHnswRoutingSection);
    EXPECT_EQ(hnsw->memory_bytes(), graph.size() + (100U * sizeof(PID)));
    const auto irq = build(Routing::IRQ, data, &inner);
    const std::string file = routing_file(*irq, 128);
    const uint64_t offsets = (3 + (3 * 4)) * sizeof(uint64_t);
    EXPECT_EQ(
        irq->memory_bytes(), section_bytes(file, kIrqRoutingSection).size() + offsets
    );
    EXPECT_EQ(section_bytes(file, kIrqSizesSection).size(), 8U + (3U * 8U));
}

}  // namespace
}  // namespace rabitqlib::ivf_ssd::detail
