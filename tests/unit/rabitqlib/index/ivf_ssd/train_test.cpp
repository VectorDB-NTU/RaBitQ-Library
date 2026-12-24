#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include "ivf_ssd/engine.hpp"
#include "ivf_ssd_test_access.hpp"
#include "ivf_ssd_test_data.hpp"
#include "kmeans_internal.hpp"
#include "rabitqlib/clustering/qgkmeans.hpp"
#include "rabitqlib/clustering/rabitqkmeans.hpp"
#include "rabitqlib/index/training.hpp"
#include "rabitqlib/utils/space.hpp"

namespace rabitqlib::ivf_ssd::detail {
namespace {
using rabitqkmeans::RaBitQKMeansParameters;

constexpr size_t kDim = 64;

// Shift the data so inner-product clusters have positive means on average.
std::vector<float> clustered(size_t num_points, size_t num_groups, uint32_t seed) {
    std::vector<float> data = rabitq_test::clustered(num_points, kDim, num_groups, seed);
    for (float& value : data) {
        value += 1.0F;
    }
    return data;
}

// Use the same sample as LloydKMeans.
std::vector<float> sample_rows(
    const std::vector<float>& data, size_t num_points, size_t count, uint32_t seed
) {
    const std::vector<size_t> indices =
        clustering::detail::sample_training_points(num_points, count, seed);
    std::vector<float> rows(indices.size() * kDim);
    for (size_t i = 0; i < indices.size(); ++i) {
        std::memcpy(&rows[i * kDim], &data[indices[i] * kDim], kDim * sizeof(float));
    }
    return rows;
}

RaBitQKMeansParameters parameters(MetricType metric, size_t max_points_per_centroid) {
    RaBitQKMeansParameters cp = default_training_parameters(metric, 7);
    cp.max_points_per_centroid = max_points_per_centroid;
    cp.num_threads = 1;
    return cp;
}

bool same_bytes(const std::vector<float>& first, const std::vector<float>& second) {
    return first.size() == second.size() &&
           std::memcmp(first.data(), second.data(), first.size() * sizeof(float)) == 0;
}

TEST(IvfSsdTrainTest, L2CentersAreTheCentroidsOfTheTrainingRows) {
    constexpr size_t kNumPoints = 2000;
    const std::vector<float> data = clustered(kNumPoints, 8, 2);
    for (const size_t sample_ratio : {size_t{40}, size_t{0}}) {
        const RaBitQKMeansParameters cp = parameters(METRIC_L2, sample_ratio);
        const std::vector<float> centers =
            train_centers(data.data(), kNumPoints, kDim, 8, METRIC_L2, cp);
        rabitqkmeans::RaBitQKMeans kmeans(kDim, 8, cp);
        kmeans.train_centroids(kNumPoints, data.data());
        EXPECT_TRUE(same_bytes(centers, kmeans.centroids)) << sample_ratio;
    }
}

TEST(IvfSsdTrainTest, LargeClusterCountsTrainWithQGKMeans) {
    constexpr size_t kNumClusters = ivf::kMaxRaBitQKMeansClusters + 1;
    constexpr size_t kNumPoints = 2 * kNumClusters;
    const std::vector<float> data = clustered(kNumPoints, 12, 1);
    for (const size_t sample_ratio : {size_t{1}, size_t{0}}) {
        RaBitQKMeansParameters cp = parameters(METRIC_L2, sample_ratio);
        cp.niter = 2;
        const std::vector<float> centers =
            train_centers(data.data(), kNumPoints, kDim, kNumClusters, METRIC_L2, cp);
        qgkmeans::QGKMeansParameters qg_cp;
        clustering::detail::copy_shared_parameters(cp, qg_cp);
        qgkmeans::QGKMeans kmeans(kDim, kNumClusters, qg_cp);
        kmeans.train_centroids(kNumPoints, data.data());
        EXPECT_TRUE(same_bytes(centers, kmeans.centroids)) << sample_ratio;
    }
}

TEST(IvfSsdTrainTest, InnerProductTrainEncodesAgainstTheClosestMultiple) {
    constexpr size_t kNumPoints = 2000;
    constexpr size_t kNumClusters = 8;
    const std::vector<float> data = clustered(kNumPoints, kNumClusters, 3);
    for (const size_t sample_ratio : {size_t{40}, size_t{0}}) {
        SCOPED_TRACE("max_points_per_centroid " + std::to_string(sample_ratio));
        RaBitQKMeansParameters cp = parameters(METRIC_IP, sample_ratio);
        cp.final_assignment = clustering::FinalAssignmentMode::Exact;
        const std::vector<float> centers =
            train_centers(data.data(), kNumPoints, kDim, kNumClusters, METRIC_IP, cp);

        // The rows k-means trains on, its unit centroids u and the exact assignment.
        const std::vector<float> rows =
            sample_ratio == 0
                ? data
                : sample_rows(data, kNumPoints, kNumClusters * sample_ratio, cp.seed);
        const size_t num_rows = rows.size() / kDim;
        rabitqkmeans::RaBitQKMeans kmeans(kDim, kNumClusters, cp);
        kmeans.train_centroids(num_rows, rows.data());
        const std::vector<float>& units = kmeans.centroids;
        std::vector<double> sums(kNumClusters, 0.0);
        std::vector<size_t> counts(kNumClusters, 0);
        for (size_t row = 0; row < num_rows; ++row) {
            size_t best = 0;
            double best_distance = std::numeric_limits<double>::infinity();
            std::vector<double> products(kNumClusters, 0.0);
            for (size_t c = 0; c < kNumClusters; ++c) {
                for (size_t d = 0; d < kDim; ++d) {
                    products[c] +=
                        static_cast<double>(rows[(row * kDim) + d]) * units[(c * kDim) + d];
                }
                const double distance = 1.0 - products[c];
                if (distance < best_distance) {
                    best_distance = distance;
                    best = c;
                }
            }
            sums[best] += products[best];
            ++counts[best];
        }
        for (size_t c = 0; c < kNumClusters; ++c) {
            ASSERT_GT(counts[c], 0U);
            double unit_sqr = 0.0;
            for (size_t d = 0; d < kDim; ++d) {
                unit_sqr +=
                    static_cast<double>(units[(c * kDim) + d]) * units[(c * kDim) + d];
            }
            EXPECT_NEAR(unit_sqr, 1.0, 1e-5);
            const double scale = (sums[c] / static_cast<double>(counts[c])) / unit_sqr;
            ASSERT_GT(scale, 0.0);
            double cosine = 0.0;
            double center_sqr = 0.0;
            for (size_t d = 0; d < kDim; ++d) {
                const float expected =
                    static_cast<float>(scale * static_cast<double>(units[(c * kDim) + d]));
                const float actual = centers[(c * kDim) + d];
                EXPECT_FLOAT_EQ(actual, expected) << "cluster " << c << " coordinate " << d;
                cosine += static_cast<double>(actual) * units[(c * kDim) + d];
                center_sqr += static_cast<double>(actual) * actual;
            }
            // The center is a multiple of the routing direction, not the unit vector.
            EXPECT_NEAR(cosine / std::sqrt(center_sqr * unit_sqr), 1.0, 1e-6);
            EXPECT_GT(center_sqr, 2.0);
        }
    }
}

TEST(IvfSsdTrainTest, InnerProductCentersFallBackToTheMeanPositiveScale) {
    constexpr size_t kNumClusters = 5;
    std::vector<float> centroids(kNumClusters * kDim, 0.0F);
    centroids[(0 * kDim) + 0] = 2.0F;  // not unit: s divides by <u, u>
    centroids[(1 * kDim) + 1] = 1.0F;
    centroids[(2 * kDim) + 2] = 1.0F;  // no rows
    centroids[(3 * kDim) + 3] = 1.0F;  // rows on the far side: s < 0
    // Cluster 4 has a zero centroid.
    struct Row {
        PID cluster;
        size_t coordinate;
        float value;
    };
    const std::vector<Row> layout = {
        {0, 0, 2.0F}, {0, 0, 4.0F}, {1, 1, 1.0F}, {3, 3, -1.0F}, {4, 4, 5.0F}};
    std::vector<float> rows(layout.size() * kDim, 0.0F);
    std::vector<PID> assignments;
    for (size_t i = 0; i < layout.size(); ++i) {
        rows[(i * kDim) + layout[i].coordinate] = layout[i].value;
        assignments.push_back(layout[i].cluster);
    }
    const std::vector<float> centers = inner_product_centers(
        centroids.data(),
        kNumClusters,
        kDim,
        rows.data(),
        assignments.data(),
        layout.size(),
        1
    );
    // The first two scales are 6/4 and 1. Their mean, 1.25, is the fallback.
    std::vector<float> expected(kNumClusters * kDim, 0.0F);
    expected[(0 * kDim) + 0] = 3.0F;
    expected[(1 * kDim) + 1] = 1.0F;
    expected[(2 * kDim) + 2] = 1.25F;
    expected[(3 * kDim) + 3] = 1.25F;
    EXPECT_EQ(centers, expected);
    EXPECT_TRUE(same_bytes(
        inner_product_centers(
            centroids.data(),
            kNumClusters,
            kDim,
            rows.data(),
            assignments.data(),
            layout.size(),
            4
        ),
        centers
    ));

    // Without a positive scale anywhere, every center is its centroid.
    const std::vector<PID> far_side = {3};
    const std::vector<float> far_row(rows.begin() + (3 * kDim), rows.begin() + (4 * kDim));
    EXPECT_EQ(
        inner_product_centers(
            centroids.data(), kNumClusters, kDim, far_row.data(), far_side.data(), 1, 1
        ),
        centroids
    );
}

TEST(IvfSsdTrainTest, Uint8RowsTrainLikeTheirFloatValues) {
    constexpr size_t kNumPoints = 1500;
    const std::vector<float> data = clustered(kNumPoints, 6, 4);
    std::vector<uint8_t> bytes(data.size());
    std::vector<float> integers(data.size());
    for (size_t i = 0; i < data.size(); ++i) {
        const float value =
            std::fmin(255.0F, std::fmax(0.0F, std::round(100.0F + 20.0F * data[i])));
        bytes[i] = static_cast<uint8_t>(value);
        integers[i] = value;
    }
    for (const MetricType metric : {METRIC_L2, METRIC_IP}) {
        for (const size_t sample_ratio : {size_t{30}, size_t{0}}) {
            const RaBitQKMeansParameters cp = parameters(metric, sample_ratio);
            EXPECT_TRUE(same_bytes(
                train_centers(bytes.data(), kNumPoints, kDim, 6, metric, cp),
                train_centers(integers.data(), kNumPoints, kDim, 6, metric, cp)
            )) << metric
               << " " << sample_ratio;
        }
    }
}

// The engine's centers

Settings engine_settings(MetricType metric, Routing routing, size_t num_clusters) {
    Settings settings;
    settings.dim = kDim;
    settings.num_clusters = num_clusters;
    settings.metric = metric;
    settings.nbits = 9;
    settings.routing = routing;
    settings.mem_dim = kDim;
    settings.seed = 13;
    return settings;
}

void expect_norms_of_rotated_centers(const IvfSsd& engine) {
    const FloatStorage& rotated = IvfSsdTestAccess::rotated_centers(engine);
    const std::vector<float>& norms = IvfSsdTestAccess::center_norms(engine);
    const std::vector<float>& sqr_norms = IvfSsdTestAccess::center_sqr_norms(engine);
    ASSERT_EQ(norms.size(), engine.num_clusters());
    ASSERT_EQ(sqr_norms.size(), engine.num_clusters());
    for (size_t c = 0; c < engine.num_clusters(); ++c) {
        const float sqr = l2norm_sqr<float>(rotated.data() + (c * kDim), kDim);
        EXPECT_EQ(sqr_norms[c], sqr);
        EXPECT_EQ(norms[c], std::sqrt(sqr));
        // The norm belongs to the encoding center, before normalization for routing.
        EXPECT_GT(norms[c], 1.5F);
    }
}

TEST(IvfSsdTrainTest, GivenMeansAreKeptBitExact) {
    const std::vector<float> means = clustered(5, 5, 5);
    for (const MetricType metric : {METRIC_L2, METRIC_IP}) {
        for (const Routing routing : {Routing::Flat, Routing::HNSW, Routing::IRQ}) {
            IvfSsd engine(engine_settings(metric, routing, 5));
            engine.set_centroids(means.data(), 2, default_training_parameters(metric, 13));
            EXPECT_TRUE(engine.is_trained());
            const FloatStorage& centers = IvfSsdTestAccess::centers(engine);
            ASSERT_EQ(centers.size(), means.size());
            EXPECT_EQ(
                std::memcmp(centers.data(), means.data(), means.size() * sizeof(float)), 0
            );
            const FloatStorage& rotated = IvfSsdTestAccess::rotated_centers(engine);
            std::vector<float> expected(kDim);
            for (size_t c = 0; c < 5; ++c) {
                IvfSsdTestAccess::rotator(engine).rotate(&means[c * kDim], expected.data());
                EXPECT_EQ(
                    std::memcmp(&rotated[c * kDim], expected.data(), kDim * sizeof(float)),
                    0
                );
            }
            if (metric == METRIC_IP) {
                expect_norms_of_rotated_centers(engine);
            } else {
                EXPECT_TRUE(IvfSsdTestAccess::center_norms(engine).empty());
            }
            EXPECT_EQ(engine.num_inner_clusters(), routing == Routing::IRQ ? 1U : 0U);
        }
    }
}

TEST(IvfSsdTrainTest, TrainSetsTheTrainedCenters) {
    constexpr size_t kNumPoints = 1200;
    const std::vector<float> data = clustered(kNumPoints, 6, 6);
    for (const MetricType metric : {METRIC_L2, METRIC_IP}) {
        const RaBitQKMeansParameters cp = parameters(metric, 50);
        IvfSsd engine(engine_settings(metric, Routing::Flat, 6));
        engine.train(data.data(), kNumPoints, cp);
        const FloatStorage& centers = IvfSsdTestAccess::centers(engine);
        const std::vector<float> expected =
            train_centers(data.data(), kNumPoints, kDim, 6, metric, cp);
        ASSERT_EQ(centers.size(), expected.size());
        EXPECT_EQ(
            std::memcmp(centers.data(), expected.data(), expected.size() * sizeof(float)), 0
        );
        if (metric == METRIC_IP) {
            expect_norms_of_rotated_centers(engine);
        }
    }
}

}  // namespace
}  // namespace rabitqlib::ivf_ssd::detail
