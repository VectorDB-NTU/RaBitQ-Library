#include "hnsw/hnsw.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <ios>
#include <iterator>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "blob.hpp"
#include "common/search_buffer.hpp"
#include "common/stored_metric.hpp"
#include "cosine.hpp"
#include "format2_file.hpp"
#include "hnsw/hnsw_dispatch.hpp"
#include "hnsw/hnsw_quant.hpp"
#include "rabitqlib/clustering/rabitqkmeans.hpp"
#include "rabitqlib/core/encoder.hpp"
#include "rabitqlib/core/metric.hpp"
#include "rabitqlib/core/rotator.hpp"
#include "rabitqlib/index/format_error.hpp"
#include "rabitqlib/index/hnsw_index.hpp"
#include "rabitqlib/index/training.hpp"
#include "rabitqlib/index/types.hpp"
#include "rabitqlib/utils/cpu_features.hpp"
#include "rabitqlib/utils/input_checks.hpp"
#include "rabitqlib/utils/space.hpp"
#include "rabitqlib/utils/tools.hpp"
#include "temp_file.hpp"

namespace rabitqlib::hnsw {

struct HnswTestAccess {
    static void quantize(HierarchicalNSW& index, PID id, const float* rotated) {
        const auto* centroid =
            reinterpret_cast<const float*>(index.centroids_memory_.get());
        quant::quantize_compact_one_bit(
            rotated, centroid, index.padded_dim_, index.bin_data(id)
        );
    }

    // Store the codes of a vector that is already in the rotated domain.
    static void store_codes(HierarchicalNSW& index, PID id, const float* rotated) {
        const auto* centroid =
            reinterpret_cast<const float*>(index.centroids_memory_.get());
        quant::quantize_split_single(
            rotated,
            centroid,
            index.padded_dim_,
            index.ex_bits_,
            index.bin_data(id),
            index.ex_data(id),
            index.metric_.kernel()
        );
    }

    static float distance(const HierarchicalNSW& index, PID target, PID query) {
        detail::QuantQuery cached;
        return index.quantized_distance(target, query, cached);
    }

    // Fill the base-layer list of node 0 with nodes 1, 2, ... and link incoming to node 0,
    // scoring with the stored codes or, given the rows of the points, with those. Returns
    // the pruned list of node 0.
    static std::vector<PID> connect(
        HierarchicalNSW& index, PID incoming, const float* exact_rows = nullptr
    ) {
        PID* neighbors = index.level0_links(0);
        index.set_link_count(neighbors, index.base_layer_max_degree_);
        for (size_t i = 0; i < index.base_layer_max_degree_; ++i) {
            neighbors[i + 1] = static_cast<PID>(i + 1);
        }
        std::fill_n(index.level0_links(incoming), index.base_layer_max_degree_ + 1, PID{0});
        maxheap<std::pair<float, PID>> candidates;
        if (exact_rows != nullptr) {
            index.construction_data_ = exact_rows;
            candidates.emplace(index.raw_distance(0, incoming), 0);
            index.mutually_connect_new_element(incoming, candidates, 0);
            index.construction_data_ = nullptr;
        } else {
            detail::QuantQuery cached;
            candidates.emplace(index.quantized_distance(0, incoming, cached), 0);
            index.mutually_connect_quant(incoming, candidates, 0, cached);
        }
        return {neighbors + 1, neighbors + 1 + index.link_count(neighbors)};
    }

    // Rotated centroids as the index quantizes with them.
    static std::vector<float> centroids(const HierarchicalNSW& index) {
        const auto* first = reinterpret_cast<const float*>(index.centroids_memory_.get());
        return {first, first + (index.num_clusters_ * index.padded_dim_)};
    }

    static PID entry_point_label(const HierarchicalNSW& index) {
        return index.entry_point_id_;
    }

    static int level(const HierarchicalNSW& index, PID label) {
        return index.element_levels_.at(label);
    }

    static void set_raw_cluster_id(HierarchicalNSW& index, PID label, PID value) {
        index.set_raw_cluster_id(label, value);
    }

    // Label the record in slot i count - 1 - i, so that a save gives a file like those of
    // releases up to 0.9 in which points are not in the slots of their labels. Use the
    // index only to save it.
    static void reverse_labels(HierarchicalNSW& index) {
        const size_t count = index.num_stored_points();
        for (size_t i = 0; i < count; ++i) {
            index.set_external_label(static_cast<PID>(i), static_cast<PID>(count - 1 - i));
        }
    }
};

namespace {
TEST(HnswQuantQueryTest, MovesPreserveOwnedQueryAndLeaveSourceReusable) {
    using detail::QuantQuery;
    static_assert(!std::is_copy_constructible_v<QuantQuery>);
    static_assert(!std::is_copy_assignable_v<QuantQuery>);
    static_assert(std::is_nothrow_move_constructible_v<QuantQuery>);
    static_assert(std::is_nothrow_move_assignable_v<QuantQuery>);
    const auto prepare = [](QuantQuery& query, PID id, float value) {
        query.rotated.assign(64, value);
        query.prepared.emplace(
            query.rotated.data(), 64, 3, quant::RabitqConfig{}, METRIC_IP
        );
        query.prepared->set_g_add(3, 2);
        query.id = id;
    };
    QuantQuery retained;
    prepare(retained, 1, 0.25F);
    {
        QuantQuery original;
        prepare(original, 7, 0.5F);
        QuantQuery moved(std::move(original));
        EXPECT_EQ(original.id, kPidMax);
        EXPECT_FALSE(original.prepared.has_value());
        ASSERT_TRUE(moved.prepared.has_value());
        EXPECT_EQ(moved.prepared->rotated_query(), moved.rotated.data());
        prepare(original, 9, 1.0F);
        EXPECT_EQ(moved.rotated.front(), 0.5F);
        retained = std::move(moved);
        EXPECT_EQ(moved.id, kPidMax);
        EXPECT_FALSE(moved.prepared.has_value());
    }
    ASSERT_TRUE(retained.prepared.has_value());
    EXPECT_EQ(retained.id, 7U);
    EXPECT_EQ(retained.prepared->rotated_query(), retained.rotated.data());
    EXPECT_EQ(retained.prepared->rotated_query()[63], 0.5F);
    EXPECT_EQ(retained.prepared->g_kbxsumq(), -240.0F);
    EXPECT_EQ(retained.prepared->g_add(), -2.0F);
    auto& alias = retained;
    retained = std::move(alias);
    ASSERT_TRUE(retained.prepared.has_value());
    EXPECT_EQ(retained.prepared->rotated_query(), retained.rotated.data());
    retained = QuantQuery{};
    EXPECT_EQ(retained.id, kPidMax);
    EXPECT_FALSE(retained.prepared.has_value());
    EXPECT_TRUE(retained.rotated.empty());
}

TEST(HnswSearchTest, EqualDistancesUseExternalLabelOrder) {
    constexpr size_t kCount = 24, kDim = 65;
    std::vector<float> data(kCount * kDim, 0), centroid(kDim, 0), queries(3 * kDim, 0);
    for (auto metric : {METRIC_L2, METRIC_IP}) {
        for (size_t bits : {1U, 4U, 9U}) {
            SCOPED_TRACE(metric);
            SCOPED_TRACE(bits);
            std::vector<PID> clusters(kCount, 0);
            HierarchicalNSW built(kCount, kDim, bits, 8, 32, 42, metric);
            built.construct(
                1, centroid.data(), kCount, data.data(), clusters.data(), 1, true
            );
            HnswTestAccess::reverse_labels(built);
            const rabitq_test::TempFile path_file("rabitq_hnsw_equal_distances.index");
            built.save(path_file.path().c_str());
            HierarchicalNSW index;
            index.load(path_file.path().c_str());
            const PID removed = 3;
            index.remove(&removed, 1);
            for (size_t threads : {1U, 3U}) {
                const auto results = index.search(queries.data(), 3, kCount, 32, threads);
                for (const auto& row : results) {
                    // Equal vectors need not make every graph node reachable.
                    // Verify the returned set's ordering, not exact-search recall.
                    ASSERT_GE(row.size(), 2U);
                    EXPECT_TRUE(std::is_sorted(row.begin(), row.end()));
                    for (const auto& result : row) {
                        EXPECT_NE(result.second, removed);
                        EXPECT_EQ(result.first, row.front().first);
                    }
                }
            }
        }
    }
}

TEST(HnswPruningTest, ScoresNewAndExistingNeighborsWithTheSameQuery) {
    constexpr size_t kDim = 64;
    constexpr size_t kCount = 6;
    constexpr PID kIncoming = kCount - 1;
    std::vector<float> data(kCount * kDim, 2.0F);
    std::fill_n(data.begin(), kDim, 1.0F);
    // A sparse residual reconstructs with a much larger norm than its source.
    // Scoring its codes and using its reconstruction as a query differ sharply.
    std::fill_n(data.begin() + (kIncoming * kDim), kDim, 0.01F);
    data[kIncoming * kDim] = 8.0F;
    std::vector<float> centroid(kDim, 0.0F);
    std::vector<PID> clusters(kCount, 0);
    HierarchicalNSW index(kCount, kDim, 1, 2, 10);
    index.construct(1, centroid.data(), kCount, data.data(), clusters.data(), 1, false);

    // Set codes directly in the rotated domain to avoid random rotation changing
    // the asymmetry, then fill node 0's base-layer list to force pruning.
    for (PID id = 0; id < kCount; ++id) {
        HnswTestAccess::quantize(index, id, data.data() + (id * kDim));
    }
    const float existing_distance = HnswTestAccess::distance(index, 1, 0);
    EXPECT_LT(HnswTestAccess::distance(index, kIncoming, 0), existing_distance);
    EXPECT_GT(HnswTestAccess::distance(index, 0, kIncoming), existing_distance);

    // The new point is closest when node 0 is the query. Its duplicate existing
    // neighbors are pruned; the reversed estimate instead retains an old point.
    EXPECT_EQ(HnswTestAccess::connect(index, kIncoming), std::vector<PID>{kIncoming});
}

// Six points with M = 2: the base-layer list of node 0 has room for four of its five
// neighbors 1 through 5. The rows are scored as they are, so cosine needs unit rows.
struct PruningFixture {
    static constexpr size_t kDim = 64;
    static constexpr PID kCount = 6;
    std::vector<float> rows = std::vector<float>(kCount * kDim, 0.0F);
    std::vector<float> centroids = std::vector<float>(kDim, 0.0F);
    std::vector<PID> clusters = std::vector<PID>(kCount, 0);
    std::vector<PID> removed;
    size_t nbits = 7;

    // Make every point a copy of one vector: of unit length for cosine and of length 2
    // otherwise, so that the inner product distance 1 - 4 between copies is not 0.
    void fill_with_copies(MetricType metric) {
        std::fill(rows.begin(), rows.end(), metric == METRIC_COSINE ? 0.125F : 0.25F);
    }

    float& at(PID id, size_t coordinate) { return rows[(id * kDim) + coordinate]; }

    [[nodiscard]] std::vector<PID> neighbors_of_0(MetricType metric, bool exact) const {
        std::vector<PID> cluster_ids = clusters;
        HierarchicalNSW index(kCount, kDim, nbits, 2, 10, 100, metric);
        index.construct(
            centroids.size() / kDim,
            centroids.data(),
            kCount,
            rows.data(),
            cluster_ids.data(),
            1,
            false
        );
        if (!removed.empty()) {
            index.remove(removed.data(), removed.size());
        }
        return HnswTestAccess::connect(index, kCount - 1, exact ? rows.data() : nullptr);
    }
};

TEST(HnswPruningTest, EqualDistancesKeepTheLargestIds) {
    // As in hnswlib the newest neighbors come first, so a new copy of a vector stays
    // linked. Node 5 is kept, then half of the list (two) of the neighbors that coincide
    // with it.
    for (const MetricType metric : {METRIC_L2, METRIC_IP, METRIC_COSINE}) {
        PruningFixture fixture;
        fixture.fill_with_copies(metric);
        for (const bool exact : {true, false}) {
            SCOPED_TRACE(
                ::testing::Message()
                << "metric " << static_cast<int>(metric) << " exact " << exact
            );
            EXPECT_EQ(fixture.neighbors_of_0(metric, exact), (std::vector<PID>{5, 4, 3}));
        }
    }
}

TEST(HnswPruningTest, StoredCopiesCoincideWithAndWithoutExData) {
    // One bit leaves no ex data to compare. Marking a copy removed changes neither its
    // codes nor its centroid.
    for (const MetricType metric : {METRIC_L2, METRIC_IP, METRIC_COSINE}) {
        for (const size_t nbits : {1U, 2U, 9U}) {
            for (const bool remove : {false, true}) {
                SCOPED_TRACE(
                    ::testing::Message() << "metric " << static_cast<int>(metric)
                                         << " nbits " << nbits << " remove " << remove
                );
                PruningFixture fixture;
                fixture.nbits = nbits;
                fixture.fill_with_copies(metric);
                if (remove) {
                    fixture.removed = {4};
                }
                EXPECT_EQ(
                    fixture.neighbors_of_0(metric, false), (std::vector<PID>{5, 4, 3})
                );
            }
        }
    }
}

TEST(HnswPruningTest, SignedZerosCoincide) {
    // Rows that differ only in the sign of their zeros are equal, not bytewise equal.
    PruningFixture fixture;
    for (PID id = 0; id < PruningFixture::kCount; ++id) {
        for (size_t i = 0; i < PruningFixture::kDim; ++i) {
            fixture.at(id, i) = id % 2 == 0 ? 0.0F : -0.0F;
        }
        fixture.at(id, 0) = 1.0F;
    }
    for (const MetricType metric : {METRIC_L2, METRIC_IP, METRIC_COSINE}) {
        SCOPED_TRACE(::testing::Message() << "metric " << static_cast<int>(metric));
        EXPECT_EQ(fixture.neighbors_of_0(metric, true), (std::vector<PID>{5, 4, 3}));
    }
}

TEST(HnswPruningTest, CopiesOfAnotherVectorPruneEachOther) {
    // Nodes 1 through 5 are copies of one vector and node 0 is orthogonal to it, so the
    // copies are closer to each other than to node 0 and the newest prunes the others.
    for (const MetricType metric : {METRIC_L2, METRIC_IP, METRIC_COSINE}) {
        PruningFixture fixture;
        fixture.fill_with_copies(metric);
        for (size_t i = 0; i < PruningFixture::kDim / 2; ++i) {
            fixture.at(0, i) *= -1.0F;
        }
        for (const size_t nbits : {1U, 7U}) {
            fixture.nbits = nbits;
            for (const bool exact : {true, false}) {
                SCOPED_TRACE(
                    ::testing::Message() << "metric " << static_cast<int>(metric)
                                         << " nbits " << nbits << " exact " << exact
                );
                EXPECT_EQ(fixture.neighbors_of_0(metric, exact), std::vector<PID>{5});
            }
        }
    }
}

TEST(HnswPruningTest, PrunedCopiesDoNotCountTowardTheCap) {
    // Under inner product, nodes 3 through 5 are closer to each other than to node 0, but
    // nodes 1 and 2, which are farther from it, are not. Pruning 3 and 4 must leave the
    // cap (two) for node 1.
    PruningFixture fixture;
    for (size_t i = 0; i < PruningFixture::kDim; ++i) {
        const bool first_half = i < PruningFixture::kDim / 2;
        fixture.at(0, i) = 0.25F;
        for (const PID id : {3U, 4U, 5U}) {
            fixture.at(id, i) = first_half ? 0.5F : 0.0F;
        }
        for (const PID id : {1U, 2U}) {
            fixture.at(id, i) = first_half ? 0.0F : 0.125F;
        }
    }
    for (const bool exact : {true, false}) {
        SCOPED_TRACE(::testing::Message() << "exact " << exact);
        EXPECT_EQ(fixture.neighbors_of_0(METRIC_IP, exact), (std::vector<PID>{2, 1, 5}));
    }
}

TEST(HnswPruningTest, EqualCodesInDifferentClustersDoNotCoincide) {
    // Each point is its own centroid, so all residuals are zero and all codes are equal.
    // Node 0 is the origin, halfway between odd and even nodes, which are opposite.
    PruningFixture fixture;
    fixture.centroids.assign(3 * PruningFixture::kDim, 0.0F);
    for (size_t i = 0; i < PruningFixture::kDim; ++i) {
        fixture.centroids[PruningFixture::kDim + i] = 0.25F;
        fixture.centroids[(2 * PruningFixture::kDim) + i] = -0.25F;
        for (PID id = 1; id < PruningFixture::kCount; ++id) {
            fixture.at(id, i) = id % 2 == 1 ? 0.25F : -0.25F;
        }
    }
    fixture.clusters = {0, 1, 2, 1, 2, 1};
    for (const MetricType metric : {METRIC_L2, METRIC_IP}) {
        for (const size_t nbits : {1U, 7U}) {
            SCOPED_TRACE(
                ::testing::Message()
                << "metric " << static_cast<int>(metric) << " nbits " << nbits
            );
            fixture.nbits = nbits;
            EXPECT_EQ(fixture.neighbors_of_0(metric, false), (std::vector<PID>{5, 4}));
        }
    }
}

TEST(HnswPruningTest, DifferentCodesInOneClusterDoNotCoincide) {
    // Without ex data, opposite vectors differ only in their one-bit codes.
    PruningFixture opposite;
    opposite.nbits = 1;
    for (PID id = 1; id < PruningFixture::kCount; ++id) {
        std::fill_n(
            opposite.rows.begin() + (id * PruningFixture::kDim),
            PruningFixture::kDim,
            id % 2 == 1 ? 0.25F : -0.25F
        );
    }
    for (const MetricType metric : {METRIC_L2, METRIC_IP}) {
        SCOPED_TRACE(::testing::Message() << "metric " << static_cast<int>(metric));
        EXPECT_EQ(opposite.neighbors_of_0(metric, false), (std::vector<PID>{5, 4}));
    }

    // Vectors with the same signs, norm and sum differ only in their ex codes. Store the
    // codes in the rotated domain, where the signs can be chosen. Odd and even nodes tie
    // under inner product with node 0 and are farther from each other than from it. With
    // four bits node 0 decodes to exactly 4, which makes the ties exact.
    constexpr size_t kDim = PruningFixture::kDim;
    constexpr PID kCount = PruningFixture::kCount;
    std::vector<float> rows(kCount * kDim, 4.0F);
    for (PID id = 1; id < kCount; ++id) {
        for (size_t i = 0; i < kDim; ++i) {
            rows[(id * kDim) + i] = (i + id) % 2 == 0 ? 3.0F : 1.0F;
        }
    }
    const std::vector<float> centroid(kDim, 0.0F);
    std::vector<PID> clusters(kCount, 0);
    HierarchicalNSW index(kCount, kDim, 4, 2, 10, 100, METRIC_IP);
    index.construct(1, centroid.data(), kCount, rows.data(), clusters.data(), 1, false);
    for (PID id = 0; id < kCount; ++id) {
        HnswTestAccess::store_codes(index, id, rows.data() + (id * kDim));
    }
    EXPECT_EQ(HnswTestAccess::connect(index, kCount - 1), (std::vector<PID>{5, 4, 3, 2}));
}

TEST(HnswPruningTest, CopiesLeaveRoomForAnotherNeighbor) {
    // Node 4 is the only neighbor of node 0 that is not a copy of it, and the farthest.
    for (const MetricType metric : {METRIC_L2, METRIC_IP, METRIC_COSINE}) {
        SCOPED_TRACE(::testing::Message() << "metric " << static_cast<int>(metric));
        PruningFixture fixture;
        fixture.fill_with_copies(metric);
        for (size_t i = 0; i < PruningFixture::kDim / 2; ++i) {
            fixture.at(4, i) *= -1.0F;
        }
        // The farthest neighbor comes first in the list.
        EXPECT_EQ(fixture.neighbors_of_0(metric, true), (std::vector<PID>{4, 5, 3, 2}));
    }
}

TEST(HnswPruningTest, TiedNeighborsThatAreNotCopiesFillTheList) {
    // Orthogonal unit vectors: the distances between different points are all equal. The
    // ones are spread over the rows, so comparing only a part of two rows is not enough.
    PruningFixture orthogonal;
    for (PID id = 0; id < PruningFixture::kCount; ++id) {
        orthogonal.at(id, id * size_t{12}) = 1.0F;
    }
    for (const MetricType metric : {METRIC_L2, METRIC_IP, METRIC_COSINE}) {
        SCOPED_TRACE(::testing::Message() << "metric " << static_cast<int>(metric));
        EXPECT_EQ(orthogonal.neighbors_of_0(metric, true), (std::vector<PID>{5, 4, 3, 2}));
    }

    // Under inner product a longer vector can be as close to a point as the point itself.
    // The ones of each row 1 through 5 are a prefix of those of the next longer row, and
    // node 0 ties with all of them. Longer rows come first or last among the ties.
    for (const bool longer_first : {true, false}) {
        SCOPED_TRACE(::testing::Message() << "longer first " << longer_first);
        PruningFixture nested;
        nested.at(0, 0) = 8.0F;
        for (PID id = 1; id < PruningFixture::kCount; ++id) {
            const PID length = longer_first ? id : PruningFixture::kCount - id;
            for (PID i = 0; i < length; ++i) {
                nested.at(id, i) = 1.0F;
            }
        }
        EXPECT_EQ(nested.neighbors_of_0(METRIC_IP, true), (std::vector<PID>{5, 4, 3, 2}));
    }
}

TEST(HnswConfigurationTest, RejectsUnsupportedMetric) {
    EXPECT_THROW(
        (HierarchicalNSW(8, 64, 1, 2, 10, 100, static_cast<MetricType>(255))),
        std::invalid_argument
    );
}

TEST(HnswOneBitSearchTest, UsesBinaryEstimateForEntryPoint) {
    constexpr size_t kDim = 64;
    constexpr size_t kCount = 8;
    std::vector<float> data(kCount * kDim);
    std::vector<float> centroid(kDim);
    std::vector<float> query(kDim);

    for (size_t i = 0; i < kDim; ++i) {
        centroid[i] = static_cast<float>(static_cast<int>(i % 13) - 6) / 5.0F;
        query[i] = centroid[i];
    }
    for (size_t point = 0; point < kCount; ++point) {
        for (size_t i = 0; i < kDim; ++i) {
            data[(point * kDim) + i] =
                centroid[i] + static_cast<float>((point + 1) * ((i % 11) + 1));
        }
    }

    std::vector<PID> cluster_ids(kCount, 0);
    HierarchicalNSW index(kCount, kDim, 1, 2, 10, 100, METRIC_L2);
    index.construct(1, centroid.data(), kCount, data.data(), cluster_ids.data(), 1, false);

    const auto results = index.search(query.data(), 1, 1, 10, 1);

    ASSERT_EQ(results.size(), 1U);
    ASSERT_EQ(results[0].size(), 1U);
    ASSERT_EQ(results[0][0].second, 0U);
    EXPECT_TRUE(std::isfinite(results[0][0].first));
    const float exact_distance = euclidean_sqr(query.data(), data.data(), kDim);
    EXPECT_NEAR(results[0][0].first, exact_distance, exact_distance * 0.1F);
}

TEST(HnswConstructionTest, ParallelConstructionProducesSearchableIndex) {
    constexpr size_t kDim = 64;
    constexpr size_t kCount = 512;
    std::mt19937 generator(42);
    std::uniform_real_distribution<float> distribution(-1, 1);
    std::vector<float> data(kCount * kDim);
    for (auto& value : data) {
        value = distribution(generator);
    }
    std::vector<float> centroid(kDim);
    std::vector<PID> cluster_ids(kCount, 0);
    HierarchicalNSW index(kCount, kDim, 4, 8, 50);
    index.construct(1, centroid.data(), kCount, data.data(), cluster_ids.data(), 8, false);

    // HNSW does not guarantee connectivity, so parallel insertion may leave a few
    // points unreachable. Check every result and the aggregate self-recall instead.
    const auto results = index.search(data.data(), kCount, 1, kCount, 1);
    ASSERT_EQ(results.size(), kCount);
    size_t self_hits = 0;
    for (size_t i = 0; i < kCount; ++i) {
        ASSERT_EQ(results[i].size(), 1U);
        EXPECT_LT(results[i][0].second, kCount);
        EXPECT_TRUE(std::isfinite(results[i][0].first));
        self_hits += results[i][0].second == i ? 1U : 0U;
    }
    // 500 local 8-thread builds missed at most 2 of 512 points.
    EXPECT_GE(self_hits, kCount * 99 / 100);
}

// Builds an index over the first `built` of `total` random vectors, leaving the
// rest as capacity for add.
struct AddFixture {
    static constexpr size_t kDim = 64;
    std::vector<float> data;
    std::vector<float> centroid;
    std::vector<PID> cluster_ids;

    AddFixture(size_t total, unsigned seed)
        : data(total * kDim), centroid(kDim, 0.0F), cluster_ids(total, 0) {
        std::mt19937 generator(seed);
        std::uniform_real_distribution<float> distribution(-1, 1);
        for (auto& value : data) {
            value = distribution(generator);
        }
    }
};

TEST(HnswAddTest, AddedPointsAreSearchable) {
    constexpr size_t kBuilt = 256;
    constexpr size_t kAdded = 64;
    constexpr size_t kTotal = kBuilt + kAdded;
    AddFixture fixture(kTotal, 7);

    HierarchicalNSW index(kTotal, AddFixture::kDim, 4, 8, 50);
    index.construct(
        1,
        fixture.centroid.data(),
        kBuilt,
        fixture.data.data(),
        fixture.cluster_ids.data(),
        1,
        false
    );
    ASSERT_EQ(index.num_points(), kBuilt);

    const auto labels = index.add(
        fixture.data.data() + (kBuilt * AddFixture::kDim),
        kAdded,
        fixture.cluster_ids.data(),
        false
    );

    ASSERT_EQ(labels.size(), kAdded);
    for (size_t i = 0; i < kAdded; ++i) {
        EXPECT_EQ(labels[i], kBuilt + i);
    }
    EXPECT_EQ(index.num_points(), kTotal);

    // Every added vector must find itself when used as its own query.
    const auto results = index.search(
        fixture.data.data() + (kBuilt * AddFixture::kDim), kAdded, 1, kTotal, 1
    );
    ASSERT_EQ(results.size(), kAdded);
    size_t exact = 0;
    for (size_t i = 0; i < kAdded; ++i) {
        ASSERT_EQ(results[i].size(), 1U);
        EXPECT_TRUE(std::isfinite(results[i][0].first));
        exact += (results[i][0].second == kBuilt + i) ? 1 : 0;
    }
    EXPECT_EQ(exact, kAdded);

    // The points placed by construct must still be reachable afterwards.
    const auto old_results = index.search(fixture.data.data(), 16, 1, kTotal, 1);
    for (size_t i = 0; i < 16; ++i) {
        EXPECT_EQ(old_results[i][0].second, i);
    }
}

TEST(HnswAddTest, SurvivesSaveAndLoad) {
    constexpr size_t kBuilt = 128;
    constexpr size_t kAdded = 32;
    constexpr size_t kTotal = kBuilt + kAdded;
    AddFixture fixture(kTotal, 11);

    const rabitq_test::TempFile path_file("hnsw_add_roundtrip.index");
    const std::filesystem::path path(path_file.path());

    {
        HierarchicalNSW index(kTotal, AddFixture::kDim, 4, 8, 50);
        index.construct(
            1,
            fixture.centroid.data(),
            kBuilt,
            fixture.data.data(),
            fixture.cluster_ids.data(),
            1,
            false
        );
        index.add(
            fixture.data.data() + (kBuilt * AddFixture::kDim),
            kAdded,
            fixture.cluster_ids.data(),
            false
        );
        index.save(path.string().c_str());
    }

    HierarchicalNSW loaded;
    loaded.load(path.string().c_str());
    EXPECT_EQ(loaded.num_points(), kTotal);
    EXPECT_EQ(loaded.max_elements(), kTotal);

    const auto results = loaded.search(
        fixture.data.data() + (kBuilt * AddFixture::kDim), kAdded, 1, kTotal, 1
    );
    for (size_t i = 0; i < kAdded; ++i) {
        EXPECT_EQ(results[i][0].second, kBuilt + i);
    }
}

TEST(HnswAddTest, RejectsBadInputWithoutDisturbingTheIndex) {
    constexpr size_t kBuilt = 64;
    constexpr size_t kTotal = kBuilt + 8;
    AddFixture fixture(kTotal, 13);

    HierarchicalNSW index(kTotal, AddFixture::kDim, 4, 8, 50);
    index.construct(
        1,
        fixture.centroid.data(),
        kBuilt,
        fixture.data.data(),
        fixture.cluster_ids.data(),
        1,
        false
    );

    const float* extra = fixture.data.data() + (kBuilt * AddFixture::kDim);
    std::vector<PID> bad_cluster(8, 5);

    EXPECT_THROW(index.add(nullptr, 8, fixture.cluster_ids.data()), std::invalid_argument);
    EXPECT_THROW(index.add(extra, 8, bad_cluster.data()), std::invalid_argument);
    // More points than the remaining capacity.
    EXPECT_THROW(index.add(extra, 9, fixture.cluster_ids.data()), std::invalid_argument);

    EXPECT_EQ(index.num_points(), kBuilt);
    EXPECT_EQ(index.add(extra, 0, fixture.cluster_ids.data()).size(), 0U);

    // The index is still searchable and still holds only what construct placed.
    const auto results = index.search(fixture.data.data(), 8, 1, kBuilt, 1);
    for (size_t i = 0; i < 8; ++i) {
        EXPECT_EQ(results[i][0].second, i);
    }
}

// Several clusters, so the per-point centroid actually varies and the correction
// terms have to pick the right one. Both metrics, since their g_add differ.
TEST(HnswAddTest, AddedPointsAreSearchableWithManyClusters) {
    constexpr size_t kBuilt = 256;
    constexpr size_t kAdded = 64;
    constexpr size_t kTotal = kBuilt + kAdded;
    constexpr size_t kClusters = 8;

    for (const MetricType metric : {METRIC_L2, METRIC_IP}) {
        AddFixture fixture(kTotal, 23);
        std::vector<float> centroids(kClusters * AddFixture::kDim);
        std::mt19937 generator(5);
        std::uniform_real_distribution<float> distribution(-1, 1);
        for (auto& value : centroids) {
            value = distribution(generator);
        }
        std::vector<PID> cluster_ids(kTotal);
        for (size_t i = 0; i < kTotal; ++i) {
            cluster_ids[i] = static_cast<PID>(i % kClusters);
        }

        HierarchicalNSW index(kTotal, AddFixture::kDim, 4, 8, 50, 100, metric);
        index.construct(
            kClusters,
            centroids.data(),
            kBuilt,
            fixture.data.data(),
            cluster_ids.data(),
            1,
            false
        );
        const auto labels = index.add(
            fixture.data.data() + (kBuilt * AddFixture::kDim),
            kAdded,
            cluster_ids.data() + kBuilt,
            false
        );
        ASSERT_EQ(labels.size(), kAdded);
        EXPECT_EQ(index.num_points(), kTotal);

        const auto results = index.search(
            fixture.data.data() + (kBuilt * AddFixture::kDim), kAdded, 1, kTotal, 1
        );
        size_t exact = 0;
        for (size_t i = 0; i < kAdded; ++i) {
            exact += (results[i][0].second == kBuilt + i) ? 1 : 0;
        }
        EXPECT_EQ(exact, kAdded);
    }
}

// Two indexes with different shapes, used one after the other: the per-thread
// query scratch must not carry over between them.
TEST(HnswAddTest, DoesNotReuseScratchAcrossIndexes) {
    constexpr size_t kCount = 64;
    for (const size_t dim : {64U, 128U}) {
        std::vector<float> data(kCount * dim);
        std::mt19937 generator(31);
        std::uniform_real_distribution<float> distribution(-1, 1);
        for (auto& value : data) {
            value = distribution(generator);
        }
        std::vector<float> centroid(dim, 0.0F);
        std::vector<PID> cluster_ids(kCount, 0);

        HierarchicalNSW index(kCount, dim, 4, 8, 50);
        index.construct(
            1, centroid.data(), kCount / 2, data.data(), cluster_ids.data(), 1, false
        );
        index.add(
            data.data() + ((kCount / 2) * dim), kCount / 2, cluster_ids.data(), false
        );

        const auto results = index.search(data.data(), kCount, 1, kCount, 1);
        for (size_t i = 0; i < kCount; ++i) {
            EXPECT_EQ(results[i][0].second, i);
        }
    }
}

TEST(HnswAddTest, RoutesToTheNearestCentroidWhenNoClustersGiven) {
    constexpr size_t kBuilt = 128;
    constexpr size_t kAdded = 32;
    constexpr size_t kTotal = kBuilt + kAdded;
    constexpr size_t kClusters = 4;
    AddFixture fixture(kTotal, 29);

    // Well-separated centroids, so the nearest one is unambiguous.
    std::vector<float> centroids(kClusters * AddFixture::kDim, 0.0F);
    for (size_t c = 0; c < kClusters; ++c) {
        centroids[(c * AddFixture::kDim) + c] = 50.0F;
    }
    std::vector<PID> cluster_ids(kTotal);
    for (size_t i = 0; i < kTotal; ++i) {
        cluster_ids[i] = static_cast<PID>(i % kClusters);
        // Push each point hard towards its centroid.
        for (size_t d = 0; d < AddFixture::kDim; ++d) {
            fixture.data[(i * AddFixture::kDim) + d] +=
                centroids[(cluster_ids[i] * AddFixture::kDim) + d];
        }
    }

    HierarchicalNSW index(kTotal, AddFixture::kDim, 4, 8, 50);
    index.construct(
        kClusters,
        centroids.data(),
        kBuilt,
        fixture.data.data(),
        cluster_ids.data(),
        1,
        false
    );
    const auto labels =
        index.add(fixture.data.data() + (kBuilt * AddFixture::kDim), kAdded, nullptr);
    ASSERT_EQ(labels.size(), kAdded);
    EXPECT_EQ(index.num_points(), kTotal);

    for (size_t i = 0; i < kAdded; ++i) {
        EXPECT_EQ(labels[i], kBuilt + i);
        EXPECT_EQ(index.cluster_id_of(labels[i]), cluster_ids[kBuilt + i]);
    }
    // ANN point IDs can vary with random rotation. Search should still return
    // valid results in the query's well-separated cluster.
    const auto results = index.search(
        fixture.data.data() + (kBuilt * AddFixture::kDim), kAdded, 1, kTotal, 1
    );
    ASSERT_EQ(results.size(), kAdded);
    for (size_t i = 0; i < kAdded; ++i) {
        ASSERT_EQ(results[i].size(), 1U);
        EXPECT_TRUE(std::isfinite(results[i][0].first));
        ASSERT_LT(results[i][0].second, kTotal);
        EXPECT_EQ(index.cluster_id_of(results[i][0].second), cluster_ids[kBuilt + i]);
    }
}

TEST(HnswResizeTest, RejectsUninitializedIndex) {
    HierarchicalNSW index;
    for (const size_t capacity : {10U, 0U}) {
        SCOPED_TRACE(capacity);
        try {
            index.resize(capacity);
            FAIL() << "Resizing an uninitialized index must fail";
        } catch (const std::logic_error& error) {
            EXPECT_STREQ(error.what(), "HNSW index must be initialized before resize");
        }
        EXPECT_EQ(index.max_elements(), 0U);
        EXPECT_EQ(index.num_points(), 0U);
    }
}

TEST(HnswUninitializedTest, RejectsSearchAndSave) {
    HierarchicalNSW index;
    const std::vector<float> query(64, 1.0F);
    for (const size_t num_queries : {1U, 0U}) {
        SCOPED_TRACE(num_queries);
        try {
            index.search(query.data(), num_queries, 1, 10, 1);
            FAIL() << "Searching an uninitialized index must fail";
        } catch (const std::logic_error& error) {
            EXPECT_STREQ(error.what(), "HNSW index must be initialized before search");
        }
    }

    const rabitq_test::TempFile path_file("rabitq_hnsw_uninitialized_save.index");
    try {
        index.save(path_file.path().c_str());
        FAIL() << "Saving an uninitialized index must fail";
    } catch (const std::logic_error& error) {
        EXPECT_STREQ(error.what(), "HNSW index must be initialized before save");
    }
    EXPECT_FALSE(std::filesystem::exists(std::filesystem::u8path(path_file.path())));
}

TEST(HnswResizeTest, RejectsZeroCapacity) {
    // A zero-byte level-0 allocation yields no storage; neither path may accept it.
    try {
        HierarchicalNSW index(0, AddFixture::kDim, 4, 8, 50);
        FAIL() << "zero-capacity construction succeeded";
    } catch (const std::invalid_argument& error) {
        EXPECT_STREQ(error.what(), "HNSW max_elements must be greater than zero");
    }

    HierarchicalNSW index(16, AddFixture::kDim, 4, 8, 50);
    try {
        index.resize(0);
        FAIL() << "zero-capacity resize succeeded";
    } catch (const std::invalid_argument& error) {
        EXPECT_STREQ(error.what(), "HNSW resize capacity must be greater than zero");
    }
    EXPECT_EQ(index.max_elements(), 16U);
}

TEST(HnswResizeTest, AllowsResizeBeforeConstruction) {
    constexpr size_t kBuilt = 64;
    constexpr size_t kCapacity = 128;
    AddFixture fixture(kBuilt, 43);
    HierarchicalNSW index(kBuilt, AddFixture::kDim, 4, 8, 50);

    ASSERT_NO_THROW(index.resize(kCapacity));
    EXPECT_EQ(index.max_elements(), kCapacity);
    EXPECT_EQ(index.num_points(), 0U);
    ASSERT_NO_THROW(index.construct(
        1,
        fixture.centroid.data(),
        kBuilt,
        fixture.data.data(),
        fixture.cluster_ids.data(),
        1,
        false
    ));
    const auto results = index.search(fixture.data.data(), 8, 1, kBuilt, 1);
    ASSERT_EQ(results.size(), 8U);
    for (size_t i = 0; i < results.size(); ++i) {
        ASSERT_EQ(results[i].size(), 1U);
        EXPECT_EQ(results[i][0].second, i);
    }
}

TEST(HnswResizeTest, GrowsCapacityAndKeepsTheGraph) {
    constexpr size_t kBuilt = 128;
    constexpr size_t kAdded = 64;
    constexpr size_t kTotal = kBuilt + kAdded;
    AddFixture fixture(kTotal, 37);

    HierarchicalNSW index(kBuilt, AddFixture::kDim, 4, 8, 50);
    index.construct(
        1,
        fixture.centroid.data(),
        kBuilt,
        fixture.data.data(),
        fixture.cluster_ids.data(),
        1,
        false
    );
    ASSERT_EQ(index.max_elements(), kBuilt);

    // Full: adding anything must fail, and leave the index usable.
    EXPECT_THROW(
        index.add(fixture.data.data() + (kBuilt * AddFixture::kDim), 1, nullptr),
        std::invalid_argument
    );
    EXPECT_EQ(index.num_points(), kBuilt);

    EXPECT_THROW(index.resize(kBuilt - 1), std::invalid_argument);
    index.resize(kTotal);
    EXPECT_EQ(index.max_elements(), kTotal);
    EXPECT_EQ(index.num_points(), kBuilt);

    // Points placed before the resize survive it.
    const auto before = index.search(fixture.data.data(), 16, 1, kBuilt, 1);
    for (size_t i = 0; i < 16; ++i) {
        EXPECT_EQ(before[i][0].second, i);
    }

    index.add(fixture.data.data() + (kBuilt * AddFixture::kDim), kAdded, nullptr);
    EXPECT_EQ(index.num_points(), kTotal);

    const auto results = index.search(fixture.data.data(), kTotal, 1, kTotal, 1);
    for (size_t i = 0; i < kTotal; ++i) {
        EXPECT_EQ(results[i][0].second, i);
    }
}

TEST(HnswResizeTest, ShrinksUnusedCapacityAndKeepsSearchResults) {
    constexpr size_t kBuilt = 128;
    AddFixture fixture(kBuilt, 37);

    HierarchicalNSW index(kBuilt, AddFixture::kDim, 4, 8, 50);
    index.construct(
        1,
        fixture.centroid.data(),
        kBuilt,
        fixture.data.data(),
        fixture.cluster_ids.data(),
        1,
        false
    );
    const auto expected = index.search(fixture.data.data(), kBuilt, 4, kBuilt, 1);

    // Grow past the 2 MiB level-0 allocation threshold, then shrink back to the
    // stored count.
    for (const size_t capacity : {size_t{32768}, kBuilt + 1, kBuilt}) {
        SCOPED_TRACE(capacity);
        index.resize(capacity);
        EXPECT_EQ(index.max_elements(), capacity);
        EXPECT_EQ(index.num_points(), kBuilt);
        EXPECT_EQ(index.search(fixture.data.data(), kBuilt, 4, kBuilt, 1), expected);
    }
}

TEST(HnswResizeTest, SurvivesSaveAndLoad) {
    constexpr size_t kBuilt = 64;
    constexpr size_t kTotal = 96;
    AddFixture fixture(kTotal, 41);

    const rabitq_test::TempFile path_file("hnsw_resize_roundtrip.index");
    const std::filesystem::path path(path_file.path());
    {
        HierarchicalNSW index(kBuilt, AddFixture::kDim, 4, 8, 50);
        index.construct(
            1,
            fixture.centroid.data(),
            kBuilt,
            fixture.data.data(),
            fixture.cluster_ids.data(),
            1,
            false
        );
        index.resize(kTotal);
        index.add(
            fixture.data.data() + (kBuilt * AddFixture::kDim), kTotal - kBuilt, nullptr
        );
        index.save(path.string().c_str());
    }

    HierarchicalNSW loaded;
    loaded.load(path.string().c_str());
    EXPECT_EQ(loaded.max_elements(), kTotal);
    EXPECT_EQ(loaded.num_points(), kTotal);
    ASSERT_NO_THROW(loaded.resize(kTotal + 8));
    EXPECT_EQ(loaded.max_elements(), kTotal + 8);
    const auto results = loaded.search(fixture.data.data(), kTotal, 1, kTotal, 1);
    for (size_t i = 0; i < kTotal; ++i) {
        EXPECT_EQ(results[i][0].second, i);
    }
}

// Labels must not depend on the order threads happen to finish in. M equals the point
// count, so the base layer holds 2M >= N - 1 links and never prunes a reverse link:
// every point stays reachable under any thread interleaving, and must be found.
TEST(HnswAddTest, ParallelAddKeepsLabelsAndTheGraph) {
    constexpr size_t kBuilt = 256;
    constexpr size_t kAdded = 256;
    constexpr size_t kTotal = kBuilt + kAdded;
    AddFixture fixture(kTotal, 53);

    HierarchicalNSW index(kTotal, AddFixture::kDim, 4, kTotal, kTotal);
    index.construct(
        1,
        fixture.centroid.data(),
        kBuilt,
        fixture.data.data(),
        fixture.cluster_ids.data(),
        8,
        false
    );
    const auto labels = index.add(
        fixture.data.data() + (kBuilt * AddFixture::kDim),
        kAdded,
        fixture.cluster_ids.data(),
        false,
        8
    );

    ASSERT_EQ(labels.size(), kAdded);
    for (size_t i = 0; i < kAdded; ++i) {
        EXPECT_EQ(labels[i], kBuilt + i);
    }
    EXPECT_EQ(index.num_points(), kTotal);

    const auto results = index.search(fixture.data.data(), kTotal, 1, kTotal, 1);
    for (size_t i = 0; i < kTotal; ++i) {
        EXPECT_EQ(results[i][0].second, i);
    }
}

// Random rows in which every copy_stride-th one repeats row 0, and how to index them.
struct RepeatedVectorCase {
    size_t num_points;
    size_t copy_stride;
    size_t batch_size;
    size_t num_threads;
    unsigned seed;
};

struct RepeatedVectorResult {
    double recall;        // recall@10 of random queries
    double copies_found;  // fraction of the copies that a search for row 0 returns
};

RepeatedVectorResult search_among_copies(MetricType metric, const RepeatedVectorCase& c) {
    constexpr size_t kDim = AddFixture::kDim;
    constexpr size_t kQueries = 100, kTopK = 10;
    AddFixture fixture(c.num_points + kQueries, c.seed);
    auto& data = fixture.data;
    size_t num_copies = 1;
    for (size_t i = c.copy_stride; i < c.num_points; i += c.copy_stride) {
        std::copy_n(data.data(), kDim, data.data() + (i * kDim));
        ++num_copies;
    }
    const auto unit = rabitq_test::normalized_rows(data, kDim);
    const float* rows = metric == METRIC_COSINE ? unit.data() : data.data();
    const auto exact_distance = [&](size_t query, size_t id) {
        const float* x = rows + ((c.num_points + query) * AddFixture::kDim);
        const float* y = rows + (id * AddFixture::kDim);
        return metric == METRIC_L2 ? euclidean_sqr(x, y, AddFixture::kDim)
                                   : -dot_product(x, y, AddFixture::kDim);
    };

    HnswOptions options;
    options.metric = metric;
    options.num_clusters = 4;
    options.seed = c.seed;
    HnswIndex index(kDim, options);
    AddOptions add_options;
    add_options.num_threads = c.num_threads;
    for (size_t first = 0; first < c.num_points; first += c.batch_size) {
        const size_t count = std::min(c.batch_size, c.num_points - first);
        index.add(data.data() + (first * kDim), count, add_options);
    }

    GraphSearchOptions search_options;
    search_options.ef_search = 200;
    std::vector<Id> ids(kQueries * kTopK);
    std::vector<float> distances(ids.size());
    index.search(
        data.data() + (c.num_points * kDim),
        kQueries,
        kTopK,
        ids.data(),
        distances.data(),
        search_options
    );
    size_t hits = 0;
    std::vector<float> exact(c.num_points);
    for (size_t query = 0; query < kQueries; ++query) {
        for (size_t id = 0; id < c.num_points; ++id) {
            exact[id] = exact_distance(query, id);
        }
        auto sorted = exact;
        std::sort(sorted.begin(), sorted.end());
        for (size_t i = 0; i < kTopK; ++i) {
            // The copies are interchangeable, so compare distances rather than IDs.
            const Id id = ids[(query * kTopK) + i];
            const bool hit = id >= 0 && static_cast<size_t>(id) < c.num_points &&
                             exact[static_cast<size_t>(id)] <= sorted[kTopK - 1];
            hits += hit ? 1U : 0U;
        }
    }

    std::vector<Id> copies(num_copies);
    std::vector<float> copy_distances(num_copies);
    index.search(
        data.data(), 1, num_copies, copies.data(), copy_distances.data(), search_options
    );
    size_t found = 0;
    for (const Id id : copies) {
        if (id != kNoId && static_cast<size_t>(id) % c.copy_stride == 0) {
            ++found;
        }
    }
    return {
        static_cast<double>(hits) / static_cast<double>(ids.size()),
        static_cast<double>(found) / static_cast<double>(num_copies)};
}

// Copies of one vector fill each other's link lists. If every copy links to the same
// earliest ones, a search that enters the group cannot leave it, whatever its ef_search.
TEST(HnswAddTest, RepeatedVectorsKeepTheGraphSearchable) {
    // One batch links by the exact vectors, later batches by the stored codes; every
    // batch holds copies.
    for (const MetricType metric : {METRIC_L2, METRIC_IP, METRIC_COSINE}) {
        for (const size_t batch_size : {size_t{1000}, size_t{250}}) {
            SCOPED_TRACE(
                ::testing::Message()
                << "metric " << static_cast<int>(metric) << " batch " << batch_size
            );
            const auto result = search_among_copies(metric, {1000, 10, batch_size, 1, 7});
            EXPECT_GE(result.recall, 0.9);
            EXPECT_EQ(result.copies_found, 1.0);
        }
    }
}

// With more copies than ef_construction (200), every candidate of a new copy can be a
// copy, and the group loses its links to other points if copies fill the lists.
TEST(HnswAddTest, LargeGroupsOfCopiesKeepTheGraphSearchable) {
    for (const MetricType metric : {METRIC_L2, METRIC_IP, METRIC_COSINE}) {
        for (const size_t batch_size : {size_t{2000}, size_t{500}}) {
            for (const size_t num_threads : {size_t{1}, size_t{4}}) {
                SCOPED_TRACE(
                    ::testing::Message()
                    << "metric " << static_cast<int>(metric) << " batch " << batch_size
                    << " threads " << num_threads
                );
                const auto result =
                    search_among_copies(metric, {2000, 5, batch_size, num_threads, 1});
                // Never below 0.93 in 450 local builds with 100 seeds.
                EXPECT_GE(result.recall, 0.9);
            }
        }
    }
}

TEST(HnswAddTest, AddIntoAnEmptyIndexBuildsFromScratch) {
    constexpr size_t kCount = 96;
    AddFixture fixture(kCount, 17);

    HierarchicalNSW index(kCount, AddFixture::kDim, 4, 8, 50);
    // construct one point so the centroids and rotator exist, then add the rest.
    index.construct(
        1,
        fixture.centroid.data(),
        1,
        fixture.data.data(),
        fixture.cluster_ids.data(),
        1,
        false
    );
    const auto labels = index.add(
        fixture.data.data() + AddFixture::kDim,
        kCount - 1,
        fixture.cluster_ids.data(),
        false
    );
    ASSERT_EQ(labels.size(), kCount - 1);
    EXPECT_EQ(index.num_points(), kCount);

    const auto results = index.search(fixture.data.data(), kCount, 1, kCount, 1);
    size_t exact = 0;
    for (size_t i = 0; i < kCount; ++i) {
        exact += (results[i][0].second == i) ? 1 : 0;
    }
    // A graph built entirely from one-bit reconstructions still has to route a
    // vector to itself; the codes distinguish points far better than they order
    // near neighbors.
    EXPECT_EQ(exact, kCount);
}

TEST(HnswConstructionTest, RejectsTooSmallM) {
    for (const size_t m : {0U, 1U}) {
        SCOPED_TRACE(m);
        try {
            HierarchicalNSW index(8, 64, 4, m, 10);
            FAIL() << "M below 2 must be rejected";
        } catch (const std::invalid_argument& error) {
            EXPECT_STREQ(error.what(), "HNSW M must be at least 2");
        }
    }
    EXPECT_NO_THROW(HierarchicalNSW(8, 64, 4, 2, 10));
}

TEST(HnswConstructionTest, RejectsInvalidInputsBeforeChangingIndex) {
    constexpr size_t kDim = 64;
    std::vector<float> data(kDim, 1.0F);
    std::vector<float> centroid(kDim, 0.0F);
    PID invalid_cluster[] = {1};
    PID valid_cluster[] = {0};
    HierarchicalNSW index(1, kDim, 4, 4, 10);

    try {
        index.construct(1, centroid.data(), 1, data.data(), invalid_cluster, 1, false);
        FAIL() << "Out-of-range cluster ID must be rejected";
    } catch (const std::invalid_argument& error) {
        EXPECT_STREQ(error.what(), "HNSW cluster ID is out of range");
    }
    EXPECT_THROW(
        index.construct(1, centroid.data(), 2, data.data(), valid_cluster, 1, false),
        std::invalid_argument
    );
    EXPECT_THROW(
        index.construct(1, centroid.data(), 1, nullptr, valid_cluster, 1, false),
        std::invalid_argument
    );
    EXPECT_NO_THROW(
        index.construct(1, centroid.data(), 1, data.data(), valid_cluster, 1, false)
    );
}

class HnswSaveTest : public ::testing::Test {
   protected:
    static constexpr size_t kDim = 64;
    static constexpr size_t kCount = 8;
    std::vector<float> data_{std::vector<float>(kCount * kDim)};
    std::vector<float> centroid_{std::vector<float>(kDim)};
    std::vector<PID> cluster_ids_{std::vector<PID>(kCount, 0)};
    HierarchicalNSW index_{kCount, kDim, 4, 4, 10};
    std::string path_;

    void SetUp() override {
        path_ = ::testing::TempDir() + "rabitq_hnsw_" +
                ::testing::UnitTest::GetInstance()->current_test_info()->name() + ".index";
        for (size_t i = 0; i < data_.size(); ++i) {
            data_[i] = static_cast<float>((i * 37) % 127) / 32.0F;
        }
        index_.construct(
            1, centroid_.data(), kCount, data_.data(), cluster_ids_.data(), 1, false
        );
    }

    void TearDown() override { std::remove(path_.c_str()); }
};

TEST_F(HnswSaveTest, RejectsUnopenableDestination) {
    try {
        index_.save((path_ + "/index").c_str());
        FAIL() << "Saving to a missing directory must fail";
    } catch (const std::runtime_error& error) {
        EXPECT_STREQ(error.what(), "HNSW cannot open index file for writing");
    }
}

TEST_F(HnswSaveTest, RejectedRebuildPreservesConstructedAndLoadedIndexes) {
    // Multiple original centroids expose a rejected rebuild replacing the
    // centroid buffer with a smaller one while retaining the old cluster IDs.
    std::vector<float> centroids(2 * kDim, 0.0F);
    centroids[kDim] = 1.0F;
    for (size_t i = 0; i < kCount; ++i) {
        cluster_ids_[i] = i % 2;
    }
    HierarchicalNSW original(kCount, kDim, 4, 4, 10);
    original.construct(2, centroids.data(), kCount, data_.data(), cluster_ids_.data(), 1);
    original.save(path_.c_str());
    HierarchicalNSW loaded;
    loaded.load(path_.c_str());
    std::vector<PID> new_clusters(kCount, 0);
    for (auto* index : {&original, &loaded}) {
        const auto before = index->search(data_.data(), kCount, 2, kCount, 1);
        try {
            index->construct(
                1, centroid_.data(), kCount, data_.data(), new_clusters.data(), 1
            );
            FAIL() << "A second construction must be rejected";
        } catch (const std::logic_error& error) {
            EXPECT_STREQ(
                error.what(), "HNSW index is already trained, constructed or loaded"
            );
        }
        EXPECT_EQ(index->num_points(), kCount);
        EXPECT_EQ(index->num_clusters(), 2U);
        EXPECT_EQ(index->search(data_.data(), kCount, 2, kCount, 1), before);
        index->save(path_.c_str());
        HierarchicalNSW roundtrip;
        roundtrip.load(path_.c_str());
        EXPECT_EQ(roundtrip.search(data_.data(), kCount, 2, kCount, 1), before);
    }
}

TEST_F(HnswSaveTest, ReportsWriteOrCloseFailure) {
    if (!std::filesystem::exists("/dev/full")) {
        GTEST_SKIP() << "/dev/full is unavailable";
    }
    // The writer's stream exception mask reports the failure, as for IVF and QG.
    EXPECT_THROW(index_.save("/dev/full"), std::ios_base::failure);
}

TEST_F(HnswSaveTest, SuccessfulSavePreservesSearchAfterLoading) {
    ASSERT_NO_THROW(index_.save(path_.c_str()));
    HierarchicalNSW loaded;
    ASSERT_NO_THROW(loaded.load(path_.c_str()));
    EXPECT_EQ(loaded.dimension(), index_.dimension());
    EXPECT_EQ(loaded.num_clusters(), index_.num_clusters());
    EXPECT_EQ(loaded.nbits(), index_.nbits());
    EXPECT_EQ(
        loaded.search(data_.data(), kCount, 2, kCount, 1),
        index_.search(data_.data(), kCount, 2, kCount, 1)
    );
}

TEST_F(HnswSaveTest, RejectsPointCountLargerThanCapacity) {
    index_.save(path_.c_str());
    // The capacity is the first field of the graph parameters.
    std::string params = rabitq_test::read_format2_section(
        path_, rabitq_test::format2::IndexKind::Hnsw, rabitq_test::kHnswSections, 512
    );
    rabitq_test::format2::put_u64(reinterpret_cast<uint8_t*>(params.data()), 1);
    rabitq_test::replace_format2_section(
        path_,
        rabitq_test::format2::IndexKind::Hnsw,
        rabitq_test::kHnswSections,
        512,
        params
    );

    HierarchicalNSW loaded;
    try {
        loaded.load(path_.c_str());
        FAIL() << "Invalid HNSW point count must be rejected";
    } catch (const std::runtime_error& error) {
        EXPECT_STREQ(error.what(), "HNSW index file has invalid graph parameters");
    }
}

// A graph with upper layers, saved in format 2 with a known seed.
class HnswFormat2Test : public ::testing::Test {
   protected:
    static constexpr size_t kDim = 64;
    static constexpr size_t kCount = 200;
    static constexpr size_t kSeed = 9;
    std::vector<float> data_{std::vector<float>(kCount * kDim)};
    std::vector<float> centroids_{std::vector<float>(2 * kDim)};
    std::vector<PID> cluster_ids_{std::vector<PID>(kCount)};
    HierarchicalNSW index_{kCount, kDim, 5, 4, 16, kSeed, METRIC_IP};
    std::string path_;

    void SetUp() override {
        path_ = ::testing::TempDir() + "rabitq_hnsw_format2_" +
                ::testing::UnitTest::GetInstance()->current_test_info()->name() + ".index";
        std::mt19937 generator(3);
        std::normal_distribution<float> normal;
        for (auto& value : data_) {
            value = normal(generator);
        }
        for (size_t i = 0; i < kCount; ++i) {
            cluster_ids_[i] = static_cast<PID>(i % 2);
        }
        index_.construct(
            2, centroids_.data(), kCount, data_.data(), cluster_ids_.data(), 1, false
        );
        const PID removed = 5;
        index_.remove(&removed, 1);
        index_.save(path_.c_str());
    }

    void TearDown() override { std::remove(path_.c_str()); }

    [[nodiscard]] rabitq_test::Format2Contents contents() const {
        return rabitq_test::read_format2_file(
            path_, rabitq_test::format2::IndexKind::Hnsw, rabitq_test::kHnswSections
        );
    }

    void expect_rejected(
        const rabitq_test::Format2Contents& damaged, const std::string& message
    ) {
        rabitq_test::write_format2_file(path_, damaged);
        HierarchicalNSW loaded;
        try {
            loaded.load(path_.c_str());
            ADD_FAILURE() << "accepted: " << message;
        } catch (const FormatError& error) {
            EXPECT_EQ(std::string(error.what()), message);
        }
    }

    // `file`, whose points are in the slots of their labels, with point `label` moved to
    // slot_of[label].
    [[nodiscard]] rabitq_test::Format2Contents with_moved_points(
        rabitq_test::Format2Contents file, const std::vector<PID>& slot_of
    ) const {
        const auto move_links = [&slot_of](char* links) {
            uint16_t degree = 0;
            std::memcpy(&degree, links, sizeof(degree));
            for (size_t edge = 1; edge <= degree; ++edge) {
                PID neighbor = 0;
                std::memcpy(&neighbor, links + (edge * sizeof(PID)), sizeof(PID));
                std::memcpy(
                    links + (edge * sizeof(PID)), &slot_of.at(neighbor), sizeof(PID)
                );
            }
        };
        const std::string records = file.bytes(514);
        const std::string levels = file.bytes(515);
        const std::string upper_links = file.bytes(516);
        const size_t record_bytes = records.size() / kCount;
        const size_t list_bytes = (index_.M() + 1) * sizeof(PID);
        std::vector<std::string> lists(kCount);  // by slot
        size_t offset = 0;
        for (size_t label = 0; label < kCount; ++label) {
            const size_t slot = slot_of[label];
            std::string record = records.substr(label * record_bytes, record_bytes);
            move_links(record.data());
            file.bytes(514).replace(slot * record_bytes, record_bytes, record);
            file.bytes(515).replace(slot * 4, 4, levels, label * 4, 4);
            uint32_t level = 0;
            std::memcpy(&level, levels.data() + (label * 4), sizeof(level));
            lists[slot] = upper_links.substr(offset, level * list_bytes);
            offset += lists[slot].size();
            for (size_t list = 0; list < level; ++list) {
                move_links(lists[slot].data() + (list * list_bytes));
            }
        }
        file.bytes(516).clear();
        for (const auto& list : lists) {
            file.bytes(516) += list;
        }
        PID entry_point = 0;
        char* stored_entry_point = file.bytes(512).data() + 64;
        std::memcpy(&entry_point, stored_entry_point, sizeof(entry_point));
        std::memcpy(stored_entry_point, &slot_of.at(entry_point), sizeof(entry_point));
        return file;
    }
};

TEST_F(HnswFormat2Test, RoundTripsTheGraphAndRecordsTheSeed) {
    const auto saved = contents();
    EXPECT_EQ(saved.header.index_kind, rabitq_test::format2::IndexKind::Hnsw);
    EXPECT_EQ(saved.header.metric, rabitq_test::format2::Metric::InnerProduct);
    EXPECT_EQ(saved.header.code_bits, 5U);
    EXPECT_EQ(saved.header.num_points, kCount);
    ASSERT_TRUE(saved.header.seed.has_value());
    EXPECT_EQ(*saved.header.seed, kSeed);
    std::vector<uint32_t> kinds;
    for (const auto& entry : saved.sections) {
        kinds.push_back(entry.first.kind);
    }
    EXPECT_EQ(kinds, (std::vector<uint32_t>{1, 512, 513, 514, 515, 516}));
    EXPECT_FALSE(rabitq_test::Format2Contents(saved).bytes(516).empty());  // upper layers

    HierarchicalNSW loaded;
    loaded.load(path_.c_str());
    EXPECT_EQ(loaded.seed(), std::optional<uint64_t>(kSeed));
    EXPECT_EQ(loaded.num_points(), kCount - 1);
    EXPECT_EQ(loaded.max_elements(), kCount);
    EXPECT_EQ(
        loaded.search(data_.data(), 4, 5, 32, 1), index_.search(data_.data(), 4, 5, 32, 1)
    );
    const std::string first = rabitq_test::Format2Contents(saved).bytes(514);
    loaded.save(path_.c_str());
    EXPECT_EQ(contents().bytes(514), first);
}

// A crafted level multiplier cannot overflow the level of a new point.
TEST_F(HnswFormat2Test, CapsTheLevelsAHugeLevelMultiplierGives) {
    constexpr size_t kAdded = 4;
    auto crafted = contents();
    const double multiplier = std::numeric_limits<double>::max();
    uint64_t multiplier_bits = 0;
    std::memcpy(&multiplier_bits, &multiplier, sizeof(multiplier_bits));
    rabitq_test::format2::put_u64(
        reinterpret_cast<uint8_t*>(crafted.bytes(512).data()) + 48, multiplier_bits
    );
    rabitq_test::write_format2_file(path_, crafted);
    HierarchicalNSW loaded;
    loaded.load(path_.c_str());
    loaded.resize(kCount + kAdded);
    loaded.add(data_.data(), kAdded, nullptr, false, 1);
    for (size_t label = kCount; label < kCount + kAdded; ++label) {
        EXPECT_EQ(HnswTestAccess::level(loaded, static_cast<PID>(label)), 64) << label;
    }
}

TEST_F(HnswFormat2Test, RejectsDimensionsBelowTheFhtMinimum) {
    auto damaged = contents();
    damaged.header.dim = 63;  // the padded dimension stays 64
    expect_rejected(damaged, "HNSW index file has an invalid code width or dimension");
}

TEST_F(HnswFormat2Test, RejectsContentsThatDoNotFitTheGraph) {
    const auto saved = contents();
    auto damaged = saved;
    damaged.remove(515);
    expect_rejected(damaged, "HNSW index file has no section kind 515");

    damaged = saved;
    damaged.bytes(516).pop_back();
    const size_t upper_bytes = rabitq_test::Format2Contents(saved).bytes(516).size();
    expect_rejected(
        damaged,
        "HNSW index file section kind 516 has " + std::to_string(upper_bytes - 1) +
            " bytes; expected " + std::to_string(upper_bytes)
    );

    damaged = saved;
    rabitq_test::format2::put_u32(
        reinterpret_cast<uint8_t*>(damaged.bytes(515).data()), 1000
    );
    expect_rejected(damaged, "HNSW index file has a point above the maximum level");

    damaged = saved;
    rabitq_test::format2::put_u32(
        reinterpret_cast<uint8_t*>(damaged.bytes(512).data()) + 60, 1
    );
    expect_rejected(damaged, "HNSW index file has invalid graph parameters");

    damaged = saved;
    damaged.bytes(515).resize(4 * (kCount - 1));
    expect_rejected(
        damaged,
        "HNSW index file section kind 515 has " + std::to_string(4 * (kCount - 1)) +
            " bytes; expected " + std::to_string(4 * kCount)
    );

    // A neighbor beyond the stored points, in the first base-layer record.
    damaged = saved;
    char* record = damaged.bytes(514).data();
    rabitq_test::format2::put_u32(reinterpret_cast<uint8_t*>(record), 1);  // one neighbor
    rabitq_test::format2::put_u32(reinterpret_cast<uint8_t*>(record) + 4, kCount);
    expect_rejected(damaged, "HNSW index file is invalid or truncated");
}

TEST_F(HnswFormat2Test, RejectsAnInvalidOrMismatchedRotator) {
    const auto saved = contents();
    const auto with_rotator = [&](RotatorType type, size_t dim, size_t padded_dim) {
        const std::unique_ptr<Rotator<float>> rotator(
            choose_rotator<float>(dim, type, padded_dim, 1)
        );
        std::string blob(rabitqlib::detail::rotator_blob_bytes(*rotator), '\0');
        rabitqlib::detail::encode_rotator_blob(
            *rotator, std::nullopt, reinterpret_cast<uint8_t*>(blob.data())
        );
        auto damaged = saved;
        damaged.bytes(1) = blob;
        return damaged;
    };

    auto damaged = saved;
    damaged.bytes(1)[70] ^= 1;
    expect_rejected(
        damaged,
        "HNSW index file has an invalid rotator (data checksum mismatch (corrupt blob))"
    );
    expect_rejected(
        with_rotator(RotatorType::FhtKacRotator, kDim, 2 * kDim),
        "HNSW index file rotator does not match its dimensions"
    );
    // HNSW writes only FHT rotations, so a matrix rotation of the right size is rejected.
    expect_rejected(
        with_rotator(RotatorType::MatrixRotator, kDim, kDim),
        "HNSW index file rotator does not match its dimensions"
    );
    // The same file with its own rotation still loads.
    EXPECT_NO_THROW(rabitq_test::write_format2_file(path_, saved));
    HierarchicalNSW loaded;
    EXPECT_NO_THROW(loaded.load(path_.c_str()));
}

TEST_F(HnswFormat2Test, UnknownReadOnlyFeaturesAllowSearchButNoChanges) {
    rabitq_test::patch_format2_header(path_, 24, 1, 8);  // an unknown ro_compat bit
    HierarchicalNSW loaded;
    ASSERT_NO_THROW(loaded.load(path_.c_str()));
    EXPECT_EQ(
        loaded.search(data_.data(), 2, 5, 32, 1), index_.search(data_.data(), 2, 5, 32, 1)
    );
    const auto expect_refused = [](const auto& operation, const std::string& name) {
        try {
            operation();
            ADD_FAILURE() << name << " was allowed";
        } catch (const std::logic_error& error) {
            EXPECT_EQ(
                std::string(error.what()),
                "HNSW index was loaded from a file with features this release cannot "
                "update, so it cannot " +
                    name
            );
        }
    };
    const PID label = 7;
    expect_refused([&] { loaded.add(data_.data(), 1, &label, false, 1); }, "add");
    expect_refused([&] { loaded.resize(kCount + 10); }, "resize");
    expect_refused([&] { loaded.remove(&label, 1); }, "remove");
    expect_refused([&] { loaded.save((path_ + ".copy").c_str()); }, "save");
    EXPECT_EQ(loaded.num_points(), kCount - 1);

    // HnswIndex reads clusters, and shrink_to_fit is refused only when it would change
    // the capacity.
    HnswIndex fitted = HnswIndex::load(path_.c_str());
    EXPECT_EQ(fitted.cluster_id_of(9), cluster_ids_[9]);
    EXPECT_EQ(fitted.cluster_id_of(5), cluster_ids_[5]);  // removed
    fitted.shrink_to_fit();
    EXPECT_EQ(fitted.capacity(), kCount);
    index_.resize(kCount + 10);
    index_.save(path_.c_str());
    rabitq_test::patch_format2_header(path_, 24, 1, 8);
    HnswIndex roomy = HnswIndex::load(path_.c_str());
    expect_refused([&] { roomy.shrink_to_fit(); }, "resize");
    EXPECT_EQ(roomy.capacity(), kCount + 10);
}

// Releases up to 0.9 saved files in which points are not in the slots of their labels: a
// multi-threaded first add took slots in thread order. cluster_id_of looks a point up by
// label.
TEST_F(HnswFormat2Test, ClusterIdOfLooksPointsUpByLabel) {
    const HnswIndex original = HnswIndex::load(path_.c_str());
    try {
        static_cast<void>(index_.cluster_id_of(static_cast<PID>(kCount)));
        ADD_FAILURE() << "a label not in the index was accepted";
    } catch (const std::invalid_argument& error) {
        EXPECT_STREQ(error.what(), "HNSW label is not in the index");
    }

    HnswTestAccess::reverse_labels(index_);
    index_.save(path_.c_str());
    HnswIndex loaded = HnswIndex::load(path_.c_str());
    // Clusters alternate by slot and kCount is even, so a lookup by the slot in the file
    // always returns the other cluster.
    for (size_t slot = 0; slot < kCount; ++slot) {
        EXPECT_EQ(
            loaded.cluster_id_of(static_cast<Id>(kCount - 1 - slot)), cluster_ids_[slot]
        );
    }
    // Slot 5 was removed and now has label kCount - 1 - 5.
    constexpr Id kRemovedLabel = kCount - 1 - 5;
    EXPECT_EQ(loaded.cluster_id_of(kRemovedLabel), cluster_ids_[5]);

    constexpr size_t kQueries = 3, kTop = 10;
    std::vector<Id> expected_ids(kQueries * kTop), ids(kQueries * kTop);
    std::vector<float> expected_distances(kQueries * kTop), distances(kQueries * kTop);
    original.search(
        data_.data(), kQueries, kTop, expected_ids.data(), expected_distances.data()
    );
    loaded.search(data_.data(), kQueries, kTop, ids.data(), distances.data());
    for (auto& id : expected_ids) {
        id = static_cast<Id>(kCount) - 1 - id;
    }
    EXPECT_EQ(ids, expected_ids);
    EXPECT_EQ(distances, expected_distances);
    const Id removed[] = {kRemovedLabel};
    EXPECT_EQ(loaded.remove(removed, 1), 0U);
}

// Loading such a file gives the index whose points are in the slots of their labels: the
// same saved bytes, upper layers and removals included, and the same results of later
// changes.
TEST_F(HnswFormat2Test, LoadMovesPointsToTheSlotsOfTheirLabels) {
    const auto file_bytes = [](const std::string& path) {
        std::ifstream file(path, std::ios::binary);
        return std::string(std::istreambuf_iterator<char>(file), {});
    };
    // Change an index and save it; returns the file and the results of a search.
    const rabitq_test::TempFile changed_file("rabitq_hnsw_moved_points_changed.index");
    const auto change = [&](HierarchicalNSW& index) {
        const std::vector<PID> removed{HnswTestAccess::entry_point_label(index), 0};
        EXPECT_EQ(index.remove(removed.data(), removed.size()), 2U);
        index.resize(kCount + 20);
        index.add(data_.data(), 20);
        EXPECT_EQ(index.num_points(), kCount + 20 - 3);
        index.save(changed_file.path().c_str());
        return std::make_pair(
            file_bytes(changed_file.path()), index.search(data_.data(), 8, 10, 64, 1)
        );
    };
    const auto original = contents();
    const std::string original_bytes = file_bytes(path_);
    HierarchicalNSW unmoved;
    unmoved.load(path_.c_str());
    ASSERT_NE(HnswTestAccess::entry_point_label(unmoved), 0U);
    const auto changed = change(unmoved);

    std::vector<PID> slots(kCount);
    std::iota(slots.begin(), slots.end(), PID{0});
    std::vector<std::vector<PID>> cases(4, slots);
    std::shuffle(cases[0].begin(), cases[0].end(), std::mt19937(5));
    std::reverse(cases[1].begin(), cases[1].end());
    std::rotate(cases[2].begin(), cases[2].begin() + 1, cases[2].end());
    std::swap(cases[3][kCount - 2], cases[3][kCount - 1]);
    for (size_t i = 0; i < cases.size(); ++i) {
        SCOPED_TRACE(i);
        rabitq_test::write_format2_file(path_, with_moved_points(original, cases[i]));
        ASSERT_NE(file_bytes(path_), original_bytes);
        HierarchicalNSW loaded;
        loaded.load(path_.c_str());
        loaded.save(path_.c_str());
        EXPECT_TRUE(file_bytes(path_) == original_bytes);
        EXPECT_TRUE(change(loaded) == changed);
    }
}

// Loading replaces an index built in memory with another capacity, code width and metric,
// and later adds, also on several threads, use the loaded capacity and locks.
TEST_F(HnswFormat2Test, LoadReplacesAnIndexBuiltInMemory) {
    const auto file_bytes = [](const std::string& path) {
        std::ifstream file(path, std::ios::binary);
        return std::string(std::istreambuf_iterator<char>(file), {});
    };
    constexpr size_t kAdded = 20;
    const rabitq_test::TempFile expected_file("rabitq_hnsw_load_over_built_expected.index");
    const rabitq_test::TempFile actual_file("rabitq_hnsw_load_over_built_actual.index");
    HierarchicalNSW expected;
    expected.load(path_.c_str());
    expected.resize(kCount + (2 * kAdded));
    expected.add(data_.data(), kAdded, nullptr, false, 1);
    expected.save(expected_file.path().c_str());

    AddFixture other(300, 5);
    HierarchicalNSW index(300, AddFixture::kDim, 2, 8, 50, 3, METRIC_L2);
    index.construct(
        1, other.centroid.data(), 300, other.data.data(), other.cluster_ids.data(), 4
    );
    index.load(path_.c_str());
    EXPECT_EQ(index.max_elements(), kCount);
    index.resize(kCount + (2 * kAdded));
    index.add(data_.data(), kAdded, nullptr, false, 1);
    index.save(actual_file.path().c_str());
    EXPECT_TRUE(file_bytes(actual_file.path()) == file_bytes(expected_file.path()));

    index.add(data_.data() + (kAdded * kDim), kAdded, nullptr, false, 8);
    EXPECT_EQ(index.num_points(), kCount - 1 + (2 * kAdded));
    for (const auto& hits : index.search(data_.data(), 4, 5, 64, 1)) {
        EXPECT_EQ(hits.size(), 5U);
    }
}

TEST_F(HnswFormat2Test, RejectsLabelsThatAreNotAPermutationOfTheSlots) {
    const auto saved = contents();
    const size_t record_bytes =
        rabitq_test::Format2Contents(saved).bytes(514).size() / kCount;
    const size_t label_offset = ((2 * index_.M()) + 2) * sizeof(PID);
    for (const PID label : {PID{4}, static_cast<PID>(kCount), kPidMax}) {
        SCOPED_TRACE(label);
        auto damaged = saved;
        char* stored = damaged.bytes(514).data() + (3 * record_bytes) + label_offset;
        PID previous = 0;
        std::memcpy(&previous, stored, sizeof(previous));
        ASSERT_EQ(previous, 3U);
        std::memcpy(stored, &label, sizeof(label));
        expect_rejected(damaged, "HNSW index file is invalid or truncated");
    }
}

TEST_F(HnswSaveTest, RejectsTruncatedFileWithoutLosingExistingIndex) {
    index_.save(path_.c_str());
    HierarchicalNSW loaded;
    loaded.load(path_.c_str());
    const auto expected = loaded.search(data_.data(), 1, 2, kCount, 1);

    std::filesystem::resize_file(path_, std::filesystem::file_size(path_) - 1);
    try {
        loaded.load(path_.c_str());
        FAIL() << "A truncated HNSW file must be rejected";
    } catch (const std::runtime_error& error) {
        EXPECT_NE(std::string(error.what()).find("HNSW"), std::string::npos);
    }
    EXPECT_EQ(loaded.search(data_.data(), 1, 2, kCount, 1), expected);
}

// Every index holds its metric this way. The kernels must never see METRIC_COSINE, so the
// value converts to MetricType only through kernel() or metric().
TEST(StoredMetricTest, SeparatesTheCallerMetricFromTheKernelMetric) {
    using index_detail::StoredMetric;
    static_assert(!std::is_convertible_v<StoredMetric, MetricType>);
    static_assert(!std::is_convertible_v<MetricType, StoredMetric>);
    for (const MetricType metric : {METRIC_L2, METRIC_IP, METRIC_COSINE}) {
        const StoredMetric stored(metric);
        EXPECT_EQ(stored.metric(), metric);
        EXPECT_EQ(stored.kernel(), metric == METRIC_COSINE ? METRIC_IP : metric);
        EXPECT_EQ(stored.cosine(), metric == METRIC_COSINE);
    }
    EXPECT_EQ(StoredMetric().metric(), METRIC_L2);
    // Files before format 2 store the kernel metric; an invalid one is kept for the
    // readers to reject, and is never read as cosine.
    const auto read = StoredMetric::from_kernel(METRIC_COSINE);
    EXPECT_EQ(read.kernel(), METRIC_COSINE);
    EXPECT_FALSE(read.cosine());
    EXPECT_EQ(StoredMetric::from_kernel(METRIC_IP).metric(), METRIC_IP);
}

TEST(HnswCosineTest, MatchesInnerProductOverNormalizedVectors) {
    constexpr size_t kDim = 65, kCount = 200, kQueries = 4, kClusters = 4;
    std::mt19937 generator(41);
    std::normal_distribution<float> normal;
    std::vector<float> raw((kCount + kQueries) * kDim);
    for (auto& value : raw) {
        value = normal(generator);
    }
    const auto rows = rabitq_test::rescaled_rows(raw, kDim);
    const std::vector<float> points(rows.begin(), rows.begin() + kCount * kDim);
    const std::vector<float> queries(rows.begin() + kCount * kDim, rows.end());
    const auto unit_points = rabitq_test::normalized_rows(points, kDim);
    const auto unit_queries = rabitq_test::normalized_rows(queries, kDim);
    auto cp = default_training_parameters(METRIC_COSINE, 7);
    cp.num_threads = 1;
    const rabitq_test::TempFile cosine_file("rabitq_hnsw_cosine.index");
    const rabitq_test::TempFile ip_file("rabitq_hnsw_cosine_ip.index");
    const rabitq_test::TempFile damaged_file("rabitq_hnsw_cosine_damaged.index");
    for (const size_t total_bits : {size_t{1}, size_t{5}}) {
        SCOPED_TRACE(total_bits);
        HierarchicalNSW cosine(kCount, kDim, total_bits, 8, 50, 7, METRIC_COSINE);
        cosine.train(kClusters, kCount, points.data(), cp);
        cosine.add(points.data(), kCount, nullptr, false, 1);
        HierarchicalNSW ip(kCount, kDim, total_bits, 8, 50, 7, METRIC_IP);
        ip.train(kClusters, kCount, unit_points.data(), cp);
        ip.add(unit_points.data(), kCount, nullptr, false, 1);
        EXPECT_EQ(cosine.metric_type(), METRIC_COSINE);

        cosine.save(cosine_file.path().c_str());
        ip.save(ip_file.path().c_str());
        rabitq_test::expect_same_sections_except_metric(
            cosine_file.path(),
            ip_file.path(),
            rabitq_test::format2::IndexKind::Hnsw,
            rabitq_test::kHnswSections
        );
        HierarchicalNSW loaded;
        loaded.load(cosine_file.path().c_str());
        EXPECT_EQ(loaded.metric_type(), METRIC_COSINE);
        const auto expected = ip.search(unit_queries.data(), kQueries, 10, 64, 1);
        EXPECT_EQ(cosine.search(queries.data(), kQueries, 10, 64, 1), expected);
        EXPECT_EQ(loaded.search(queries.data(), kQueries, 10, 64, 2), expected);

        // A failed load keeps the metric; loading an inner-product file replaces it.
        {
            std::ofstream damaged(damaged_file.path(), std::ios::binary);
            damaged << "not an index";
        }
        EXPECT_THROW(loaded.load(damaged_file.path().c_str()), std::runtime_error);
        EXPECT_EQ(loaded.metric_type(), METRIC_COSINE);
        loaded.load(ip_file.path().c_str());
        EXPECT_EQ(loaded.metric_type(), METRIC_IP);
        EXPECT_EQ(
            loaded.search(queries.data(), kQueries, 10, 64, 1),
            ip.search(queries.data(), kQueries, 10, 64, 1)
        );
    }

    // construct and set_centroids scale given centroids to unit length, as the data is,
    // so centroids far from the unit sphere match their scaled copies.
    std::vector<float> centroids(points.begin(), points.begin() + (kClusters * kDim));
    for (auto& value : centroids) {
        value *= 100.0F;  // like cluster means of unscaled data
    }
    const auto unit_centroids = rabitq_test::normalized_rows(centroids, kDim);
    std::vector<PID> cosine_ids(kCount);
    for (size_t i = 0; i < kCount; ++i) {
        cosine_ids[i] = static_cast<PID>(i % kClusters);
    }
    std::vector<PID> ip_ids = cosine_ids;
    HierarchicalNSW cosine(kCount, kDim, 5, 8, 50, 7, METRIC_COSINE);
    cosine.construct(
        kClusters, centroids.data(), kCount, points.data(), cosine_ids.data(), 1
    );
    HierarchicalNSW ip(kCount, kDim, 5, 8, 50, 7, METRIC_IP);
    ip.construct(
        kClusters, unit_centroids.data(), kCount, unit_points.data(), ip_ids.data(), 1
    );
    const auto expected = ip.search(unit_queries.data(), kQueries, 10, 64, 1);
    EXPECT_EQ(cosine.search(queries.data(), kQueries, 10, 64, 1), expected);

    HierarchicalNSW given(kCount, kDim, 5, 8, 50, 7, METRIC_COSINE);
    given.set_centroids(kClusters, centroids.data());
    given.add(points.data(), kCount, cosine_ids.data(), false, 1);
    HierarchicalNSW given_ip(kCount, kDim, 5, 8, 50, 7, METRIC_IP);
    given_ip.set_centroids(kClusters, unit_centroids.data());
    given_ip.add(unit_points.data(), kCount, ip_ids.data(), false, 1);
    given.save(cosine_file.path().c_str());
    given_ip.save(ip_file.path().c_str());
    rabitq_test::expect_same_sections_except_metric(
        cosine_file.path(),
        ip_file.path(),
        rabitq_test::format2::IndexKind::Hnsw,
        rabitq_test::kHnswSections
    );
    EXPECT_EQ(
        given.search(queries.data(), kQueries, 10, 64, 1),
        given_ip.search(unit_queries.data(), kQueries, 10, 64, 1)
    );
}

TEST(HnswCosineTest, ChecksTrainingDataAndEstimatesZeroVectors) {
    constexpr size_t kDim = 64, kCount = 100;
    std::mt19937 generator(45);
    std::normal_distribution<float> normal;
    std::vector<float> points(kCount * kDim);
    for (auto& value : points) {
        value = normal(generator);
    }
    auto bad = points;
    bad[3] = std::numeric_limits<float>::infinity();
    HierarchicalNSW untrained(kCount, kDim, 9, 8, 50, 7, METRIC_COSINE);
    try {
        untrained.train(
            2, kCount, bad.data(), default_training_parameters(METRIC_COSINE, 7)
        );
        ADD_FAILURE() << "trained on an infinite value";
    } catch (const std::invalid_argument& error) {
        EXPECT_STREQ(error.what(), "HNSW training data must contain only finite values");
    }

    // Point 0 is zero. At 9 bits, estimates of its true distance 1 are close to 1.
    std::fill(points.begin(), points.begin() + kDim, 0.0F);
    HierarchicalNSW index(kCount, kDim, 9, 8, 50, 7, METRIC_COSINE);
    index.train(2, kCount, points.data(), default_training_parameters(METRIC_COSINE, 7));
    index.add(points.data(), kCount, nullptr, false, 1);
    const std::vector<float> zero(kDim, 0.0F);
    const auto from_zero = index.search(zero.data(), 1, 10, 64, 1);
    ASSERT_EQ(from_zero[0].size(), 10U);
    for (const auto& [distance, id] : from_zero[0]) {
        EXPECT_NEAR(distance, 1.0F, 0.05F) << id;
    }
    const auto from_point = index.search(points.data() + kDim, 1, kCount, kCount, 1);
    bool found = false;
    for (const auto& [distance, id] : from_point[0]) {
        if (id == 0) {
            found = true;
            EXPECT_NEAR(distance, 1.0F, 0.05F);
        }
    }
    EXPECT_TRUE(found);
}

using Results = std::vector<std::vector<std::pair<float, PID>>>;

struct RemoveCase {
    MetricType metric;
    size_t bits;
};

std::vector<RemoveCase> remove_cases() {
    std::vector<RemoveCase> cases;
    for (const MetricType metric : {METRIC_L2, METRIC_IP}) {
        for (const size_t bits : {1U, 2U, 4U, 8U, 9U}) {
            cases.push_back({metric, bits});
        }
    }
    return cases;
}

// Constructs the first `count` points of `fixture` into an index that has room
// for `capacity`.
std::unique_ptr<HierarchicalNSW> build_for_remove(
    AddFixture& fixture,
    size_t count,
    size_t capacity,
    const RemoveCase& config,
    size_t num_threads = 1,
    size_t M = 8
) {
    auto index = std::make_unique<HierarchicalNSW>(
        capacity, AddFixture::kDim, config.bits, M, 50, 100, config.metric
    );
    index->construct(
        1,
        fixture.centroid.data(),
        count,
        fixture.data.data(),
        fixture.cluster_ids.data(),
        num_threads,
        false
    );
    return index;
}

// With k and ef at the point count, the search returns every point reachable
// from the entry point. HNSW does not promise that every point is reachable, so
// the tests compare against the same index without removals.
Results search_everything(
    HierarchicalNSW& index, const AddFixture& fixture, size_t queries
) {
    const size_t count = index.num_stored_points();
    return index.search(fixture.data.data(), queries, count, count, 1);
}

// `before` without the removed labels, in the same order.
Results without_removed(const Results& before, const std::vector<bool>& removed) {
    Results kept(before.size());
    for (size_t q = 0; q < before.size(); ++q) {
        std::copy_if(
            before[q].begin(),
            before[q].end(),
            std::back_inserter(kept[q]),
            [&](const std::pair<float, PID>& hit) { return !removed[hit.second]; }
        );
    }
    return kept;
}

// A copy through save and load: the same rotator, codes and graph.
std::unique_ptr<HierarchicalNSW> copy_of(
    const HierarchicalNSW& index, const std::string& name
) {
    const rabitq_test::TempFile file(name);
    index.save(file.path().c_str());
    auto copy = std::make_unique<HierarchicalNSW>();
    copy->load(file.path().c_str());
    return copy;
}

std::vector<char> saved_bytes(const HierarchicalNSW& index, const std::string& path) {
    index.save(path.c_str());
    std::ifstream file(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
}

TEST(HnswConstructionTest, SeedReproducesRotationCodesAndSerialSearch) {
    constexpr size_t kCount = 65;
    AddFixture fixture(kCount, 47);
    const rabitq_test::TempFile path_file("rabitq_hnsw_seed.index");
    const std::string& path = path_file.path();
    for (auto metric : {METRIC_L2, METRIC_IP}) {
        std::vector<char> expected_bytes;
        Results expected_results;
        for (size_t seed : {42U, 42U, 43U}) {
            HierarchicalNSW index(kCount, AddFixture::kDim, 4, 8, 32, seed, metric);
            index.construct(
                1,
                fixture.centroid.data(),
                kCount,
                fixture.data.data(),
                fixture.cluster_ids.data(),
                1
            );
            const auto bytes = saved_bytes(index, path);
            const auto results = index.search(fixture.data.data(), 5, 10, kCount, 1);
            if (expected_bytes.empty()) {
                expected_bytes = bytes;
                expected_results = results;
            } else if (seed == 42) {
                EXPECT_EQ(bytes, expected_bytes);
                EXPECT_EQ(results, expected_results);
            } else {
                EXPECT_NE(bytes, expected_bytes);
            }
        }
    }
}

TEST(HnswRemoveTest, ExcludesRemovedPointsAndKeepsSurvivors) {
    constexpr size_t kCount = 120;
    constexpr size_t kNumQueries = 8;
    for (const auto& config : remove_cases()) {
        SCOPED_TRACE(
            ::testing::Message()
            << "metric " << static_cast<int>(config.metric) << " bits " << config.bits
        );
        AddFixture fixture(kCount, 59);
        auto index = build_for_remove(fixture, kCount, kCount, config);
        const Results before = search_everything(*index, fixture, kNumQueries);

        // Every third point, the last one, and a repeated label.
        std::vector<PID> labels;
        std::vector<bool> removed(kCount, false);
        for (PID label = 0; label < kCount; label += 3) {
            labels.push_back(label);
            removed[label] = true;
        }
        labels.push_back(kCount - 1);
        removed[kCount - 1] = true;
        labels.push_back(0);
        const auto unique =
            static_cast<size_t>(std::count(removed.begin(), removed.end(), true));

        EXPECT_EQ(index->remove(labels.data(), labels.size()), unique);
        EXPECT_EQ(index->remove(labels.data(), labels.size()), 0U);
        EXPECT_EQ(index->num_points(), kCount - unique);
        EXPECT_EQ(index->num_stored_points(), kCount);

        // Survivors keep their order and their distances.
        EXPECT_EQ(
            search_everything(*index, fixture, kNumQueries),
            without_removed(before, removed)
        );

        // A small ef still fills k with live points only.
        const auto top = index->search(fixture.data.data(), kNumQueries, 10, 10, 1);
        for (const auto& hits : top) {
            EXPECT_EQ(hits.size(), 10U);
            for (const auto& hit : hits) {
                EXPECT_FALSE(removed[hit.second]) << hit.second;
                EXPECT_TRUE(std::isfinite(hit.first));
            }
        }
    }
}

TEST(HnswRemoveTest, RemovingTheEntryPointKeepsSearchWorking) {
    constexpr size_t kCount = 160;
    for (const auto& config : remove_cases()) {
        SCOPED_TRACE(
            ::testing::Message()
            << "metric " << static_cast<int>(config.metric) << " bits " << config.bits
        );
        AddFixture fixture(kCount, 61);
        auto index = build_for_remove(fixture, kCount, kCount, config);
        const Results before = search_everything(*index, fixture, 1);
        const PID entry = HnswTestAccess::entry_point_label(*index);
        std::vector<bool> removed(kCount, false);
        removed[entry] = true;
        ASSERT_EQ(index->remove(&entry, 1), 1U);

        // Every search starts at the removed entry point and must still return k
        // live points without it.
        const auto results = index->search(fixture.data.data(), kCount, 10, 10, 1);
        for (const auto& hits : results) {
            EXPECT_EQ(hits.size(), 10U);
            for (const auto& hit : hits) {
                EXPECT_NE(hit.second, entry);
            }
        }
        EXPECT_EQ(search_everything(*index, fixture, 1), without_removed(before, removed));
    }
}

TEST(HnswRemoveTest, SearchReachesLivePointsThroughRemovedOnes) {
    constexpr size_t kCount = 200;
    constexpr size_t kStride = 10;
    for (const auto& config : remove_cases()) {
        SCOPED_TRACE(
            ::testing::Message()
            << "metric " << static_cast<int>(config.metric) << " bits " << config.bits
        );
        AddFixture fixture(kCount, 67);
        auto index = build_for_remove(fixture, kCount, kCount, config, 1, 4);
        const Results before = search_everything(*index, fixture, kCount);

        // Keep one point in ten. Most paths between the survivors now pass through
        // removed points, which search must still walk through to reach every
        // survivor it reached before.
        std::vector<PID> labels;
        std::vector<bool> removed(kCount, false);
        for (PID label = 0; label < kCount; ++label) {
            if (label % kStride != 0) {
                labels.push_back(label);
                removed[label] = true;
            }
        }
        ASSERT_EQ(index->remove(labels.data(), labels.size()), labels.size());

        EXPECT_EQ(
            search_everything(*index, fixture, kCount), without_removed(before, removed)
        );
    }
}

TEST(HnswRemoveTest, SurvivesSaveLoadResizeAndLaterAdds) {
    constexpr size_t kBuilt = 96;
    constexpr size_t kAdded = 32;
    constexpr size_t kTotal = kBuilt + kAdded;
    const rabitq_test::TempFile path_file("rabitq_hnsw_remove_roundtrip.index");
    const std::string& path = path_file.path();
    for (const auto& config : remove_cases()) {
        SCOPED_TRACE(
            ::testing::Message()
            << "metric " << static_cast<int>(config.metric) << " bits " << config.bits
        );
        AddFixture fixture(kTotal, 73);
        auto index = build_for_remove(fixture, kBuilt, kBuilt, config);
        const auto plain = copy_of(*index, "rabitq_hnsw_remove_plain.index");
        std::vector<PID> labels;
        std::vector<bool> removed(kTotal, false);
        for (PID label = 1; label < kBuilt; label += 4) {
            labels.push_back(label);
            removed[label] = true;
        }
        ASSERT_EQ(index->remove(labels.data(), labels.size()), labels.size());
        const Results expected = search_everything(*index, fixture, 4);

        index->save(path.c_str());
        HierarchicalNSW loaded;
        loaded.load(path.c_str());
        EXPECT_EQ(search_everything(loaded, fixture, 4), expected);
        EXPECT_EQ(loaded.remove(labels.data(), labels.size()), 0U);

        // Resizing copies the marks with the rest of the base layer.
        index->resize(kTotal);
        loaded.resize(kTotal);
        EXPECT_EQ(search_everything(loaded, fixture, 4), expected);

        // New points can be linked through removed ones. A new point's level depends
        // only on the index's seed, which save/load keeps, and on its label.
        const float* extra = fixture.data.data() + (kBuilt * AddFixture::kDim);
        plain->resize(kTotal);
        for (HierarchicalNSW* copy : {index.get(), &loaded, plain.get()}) {
            copy->add(extra, kAdded, fixture.cluster_ids.data());
        }
        const Results grown = search_everything(*index, fixture, kTotal);
        EXPECT_EQ(grown, without_removed(grown, removed));
        const auto reloaded = copy_of(*index, "rabitq_hnsw_remove_grown.index");
        EXPECT_EQ(search_everything(*reloaded, fixture, kTotal), grown);
        EXPECT_EQ(
            search_everything(loaded, fixture, kTotal),
            without_removed(search_everything(*plain, fixture, kTotal), removed)
        );
    }
}

TEST(HnswRemoveTest, RejectsBadInputAndRemovesNothingOnFailure) {
    constexpr size_t kCount = 64;
    const PID one = 3;
    HierarchicalNSW unbuilt;
    try {
        unbuilt.remove(&one, 1);
        FAIL() << "Removing from an index that was never built must fail";
    } catch (const std::logic_error& error) {
        EXPECT_STREQ(
            error.what(), "HNSW index must be constructed or loaded before remove"
        );
    }
    HierarchicalNSW unconstructed(kCount, AddFixture::kDim, 4, 8, 50);
    EXPECT_THROW(unconstructed.remove(&one, 1), std::logic_error);

    AddFixture fixture(kCount, 79);
    auto index = build_for_remove(fixture, kCount, kCount, {METRIC_L2, 4});
    const rabitq_test::TempFile path_file("rabitq_hnsw_remove_rejects.index");
    const std::string& path = path_file.path();
    const auto expected = saved_bytes(*index, path);

    const std::vector<PID> unknown{3, kCount};
    try {
        index->remove(unknown.data(), unknown.size());
        FAIL() << "An unknown label must be rejected";
    } catch (const std::invalid_argument& error) {
        EXPECT_STREQ(error.what(), "HNSW remove label is not in the index");
    }
    EXPECT_THROW(index->remove(nullptr, 1), std::invalid_argument);
    EXPECT_EQ(index->remove(nullptr, 0), 0U);
    EXPECT_EQ(saved_bytes(*index, path), expected);

    // Label 3 was valid in the rejected call, so it is still there to remove.
    EXPECT_EQ(index->remove(&one, 1), 1U);
}

TEST(HnswRemoveTest, RemovingEveryPointReturnsNoResults) {
    constexpr size_t kBuilt = 64;
    constexpr size_t kAdded = 16;
    AddFixture fixture(kBuilt + kAdded, 83);
    auto index = build_for_remove(fixture, kBuilt, kBuilt, {METRIC_IP, 1});
    std::vector<PID> labels(kBuilt);
    for (PID label = 0; label < kBuilt; ++label) {
        labels[label] = label;
    }
    ASSERT_EQ(index->remove(labels.data(), labels.size()), kBuilt);
    for (const auto& hits : index->search(fixture.data.data(), 4, 10, 10, 1)) {
        EXPECT_TRUE(hits.empty());
    }
    for (const auto& hits : search_everything(*index, fixture, 4)) {
        EXPECT_TRUE(hits.empty());
    }

    // The graph of removed points still carries new ones.
    index->resize(kBuilt + kAdded);
    const float* extra = fixture.data.data() + (kBuilt * AddFixture::kDim);
    index->add(extra, kAdded, fixture.cluster_ids.data());
    const auto results = index->search(extra, kAdded, 1, kBuilt + kAdded, 1);
    for (size_t i = 0; i < kAdded; ++i) {
        ASSERT_EQ(results[i].size(), 1U);
        EXPECT_GE(results[i][0].second, kBuilt);
    }
}

TEST(HnswRemoveTest, LoadRejectsAnOutOfRangeClusterEvenWithTheMark) {
    constexpr size_t kCount = 32;
    AddFixture fixture(kCount, 89);
    auto index = build_for_remove(fixture, kCount, kCount, {METRIC_L2, 4});
    const PID one = 5;
    ASSERT_EQ(index->remove(&one, 1), 1U);

    const rabitq_test::TempFile path_file("rabitq_hnsw_remove_bad_cluster.index");
    const std::string& path = path_file.path();
    index->save(path.c_str());
    HierarchicalNSW loaded;
    ASSERT_NO_THROW(loaded.load(path.c_str()));

    // Cluster 1 does not exist in a one-cluster index, marked or not.
    HnswTestAccess::set_raw_cluster_id(*index, one, 0x80000001U);
    index->save(path.c_str());
    try {
        loaded.load(path.c_str());
        FAIL() << "A marked out-of-range cluster ID must be rejected";
    } catch (const std::runtime_error& error) {
        EXPECT_STREQ(error.what(), "HNSW index file is invalid or truncated");
    }
}

TEST(HnswInputTest, RejectsNonFiniteAndOversizedCoordinatesBeforeMutation) {
    constexpr size_t kDim = 64;
    constexpr size_t kCount = 16;
    constexpr size_t kClusters = 2;
    std::mt19937 gen(905);
    std::normal_distribution<float> normal;
    std::vector<float> data(kCount * kDim);
    std::vector<float> centroids(kClusters * kDim);
    std::vector<float> extra(2 * kDim);
    std::vector<float> queries(2 * kDim);
    for (auto* values : {&data, &centroids, &extra, &queries}) {
        for (auto& value : *values) {
            value = normal(gen);
        }
    }
    std::vector<PID> cluster_ids(kCount);
    for (size_t i = 0; i < kCount; ++i) {
        cluster_ids[i] = static_cast<PID>(i % kClusters);
    }
    const float bound = max_coordinate_magnitude(kDim);
    const std::array<float, 4> rejected{
        std::numeric_limits<float>::quiet_NaN(),
        std::numeric_limits<float>::infinity(),
        -std::numeric_limits<float>::infinity(),
        2.0F * bound,
    };
    const auto message_for = [](float value, const char* what) {
        return std::string(what) + (std::isfinite(value)
                                        ? " exceeds the safe float32 coordinate range"
                                        : " must contain only finite values");
    };
    const auto expect_message = [](const auto& call, const std::string& message) {
        try {
            call();
            ADD_FAILURE() << "expected: " << message;
        } catch (const std::invalid_argument& error) { EXPECT_EQ(error.what(), message); }
    };

    HierarchicalNSW index(kCount + 2, kDim, 4, 8, 32);
    for (float value : rejected) {
        auto bad_data = data;
        bad_data[kDim + 3] = value;
        expect_message(
            [&] {
                index.construct(
                    kClusters,
                    centroids.data(),
                    kCount,
                    bad_data.data(),
                    cluster_ids.data(),
                    1
                );
            },
            message_for(value, "HNSW construction data")
        );
        auto bad_centroids = centroids;
        bad_centroids.back() = value;
        expect_message(
            [&] {
                index.construct(
                    kClusters,
                    bad_centroids.data(),
                    kCount,
                    data.data(),
                    cluster_ids.data(),
                    1
                );
            },
            message_for(value, "HNSW construction centroids")
        );
        EXPECT_EQ(index.num_stored_points(), 0U);
    }
    ASSERT_NO_THROW(index.construct(
        kClusters, centroids.data(), kCount, data.data(), cluster_ids.data(), 1
    ));
    ASSERT_EQ(index.num_stored_points(), kCount);

    for (float value : rejected) {
        auto bad_extra = extra;
        bad_extra[kDim] = value;
        expect_message(
            [&] { index.add(bad_extra.data(), 2, nullptr, false, 1); },
            message_for(value, "HNSW add data")
        );
        EXPECT_EQ(index.num_stored_points(), kCount);
        auto bad_queries = queries;
        bad_queries[kDim + 1] = value;
        expect_message(
            [&] { index.search(bad_queries.data(), 2, 3, 10, 1); },
            message_for(value, "HNSW search queries")
        );
    }
    // The bound itself is accepted everywhere.
    auto edge = extra;
    edge[0] = bound;
    edge[kDim] = -bound;
    ASSERT_NO_THROW(index.add(edge.data(), 2, nullptr, false, 1));
    EXPECT_EQ(index.num_stored_points(), kCount + 2);
    auto edge_queries = queries;
    edge_queries[0] = bound;
    EXPECT_EQ(index.search(edge_queries.data(), 2, 3, 10, 1).size(), 2U);
}

TEST(HnswSearchTest, ClampsEfToStoredPointsAndChecksClusterLookups) {
    constexpr size_t kDim = 64;
    constexpr size_t kCount = 24;
    constexpr size_t kClusters = 3;
    std::mt19937 gen(906);
    std::normal_distribution<float> normal;
    std::vector<float> data(kCount * kDim);
    std::vector<float> centroids(kClusters * kDim);
    for (auto* values : {&data, &centroids}) {
        for (auto& value : *values) {
            value = normal(gen);
        }
    }
    std::vector<PID> cluster_ids(kCount);
    for (size_t i = 0; i < kCount; ++i) {
        cluster_ids[i] = static_cast<PID>(i % kClusters);
    }

    HierarchicalNSW unbuilt;
    EXPECT_THROW(unbuilt.cluster_id_of(0), std::logic_error);

    HierarchicalNSW index(kCount, kDim, 4, 8, 32);
    index.construct(
        kClusters, centroids.data(), kCount, data.data(), cluster_ids.data(), 1
    );
    for (size_t i = 0; i < kCount; ++i) {
        EXPECT_EQ(index.cluster_id_of(static_cast<PID>(i)), cluster_ids[i]);
    }
    EXPECT_THROW(index.cluster_id_of(static_cast<PID>(kCount)), std::invalid_argument);
    EXPECT_THROW(index.cluster_id_of(kPidMax), std::invalid_argument);

    // A search window beyond the stored point count neither allocates for it nor
    // changes the results of an exhaustive window.
    const auto exhaustive = index.search(data.data(), 2, 5, kCount, 1);
    const auto huge = index.search(data.data(), 2, 5, size_t{1} << 40, 1);
    ASSERT_EQ(huge.size(), exhaustive.size());
    for (size_t q = 0; q < huge.size(); ++q) {
        EXPECT_EQ(huge[q], exhaustive[q]);
    }
}

// Two centroids and alternating cluster IDs for AddFixture data.
struct TrainFixture : AddFixture {
    std::vector<float> centroids;

    TrainFixture(size_t total, unsigned seed)
        : AddFixture(total, seed), centroids(2 * kDim, 0.0F) {
        centroids[0] = 0.5F;
        centroids[kDim] = -0.5F;
        for (size_t i = 0; i < total; ++i) {
            cluster_ids[i] = static_cast<PID>(i % 2);
        }
    }
};

TEST(HnswTrainTest, UntrainedIndexRejectsAddAndSaveWithoutChangingState) {
    constexpr size_t kCount = 64;
    TrainFixture fixture(kCount, 101);
    HierarchicalNSW index(kCount, AddFixture::kDim, 4, 8, 50);
    EXPECT_FALSE(index.is_trained());

    try {
        index.add(fixture.data.data(), kCount, nullptr, false, 1);
        FAIL() << "adding to an untrained index succeeded";
    } catch (const std::logic_error& error) {
        EXPECT_STREQ(
            error.what(), "HNSW index must be trained, constructed or loaded before add"
        );
    }
    const rabitq_test::TempFile path_file("rabitq_hnsw_untrained.index");
    try {
        index.save(path_file.path().c_str());
        FAIL() << "saving an index without points succeeded";
    } catch (const std::logic_error& error) {
        EXPECT_STREQ(error.what(), "HNSW index has no points to save; add points first");
    }
    EXPECT_FALSE(std::filesystem::exists(std::filesystem::u8path(path_file.path())));
    // Searching an empty index, trained or not, returns no results.
    const auto results = index.search(fixture.data.data(), 1, 1, 10, 1);
    ASSERT_EQ(results.size(), 1U);
    EXPECT_TRUE(results[0].empty());

    EXPECT_FALSE(index.is_trained());
    EXPECT_EQ(index.num_stored_points(), 0U);
    EXPECT_EQ(index.max_elements(), kCount);
    index.set_centroids(2, fixture.centroids.data());
    auto cluster_ids = fixture.cluster_ids;
    try {
        index.construct(
            2, fixture.centroids.data(), kCount, fixture.data.data(), cluster_ids.data(), 1
        );
        FAIL() << "constructing a trained index succeeded";
    } catch (const std::logic_error& error) {
        EXPECT_STREQ(error.what(), "HNSW index is already trained, constructed or loaded");
    }
    EXPECT_EQ(index.num_stored_points(), 0U);
    index.add(fixture.data.data(), kCount, nullptr, false, 1);
    EXPECT_EQ(index.num_points(), kCount);
}

TEST(HnswTrainTest, SetCentroidsAndFirstAddMatchConstructByteForByte) {
    constexpr size_t kCount = 160;
    TrainFixture fixture(kCount, 103);
    const rabitq_test::TempFile path_file("rabitq_hnsw_set_centroids.index");
    const std::string& path = path_file.path();

    for (auto metric : {METRIC_L2, METRIC_IP}) {
        for (size_t bits : {1UL, 4UL, 9UL}) {
            for (const bool fast_quantization : {false, true}) {
                SCOPED_TRACE(
                    ::testing::Message()
                    << "metric=" << (metric == METRIC_L2 ? "l2" : "ip") << " bits=" << bits
                    << " fast=" << fast_quantization
                );
                auto cluster_ids = fixture.cluster_ids;
                HierarchicalNSW constructed(
                    kCount, AddFixture::kDim, bits, 8, 50, 7, metric
                );
                constructed.construct(
                    2,
                    fixture.centroids.data(),
                    kCount,
                    fixture.data.data(),
                    cluster_ids.data(),
                    1,
                    fast_quantization
                );
                const auto expected = saved_bytes(constructed, path);

                HierarchicalNSW added(kCount, AddFixture::kDim, bits, 8, 50, 7, metric);
                added.set_centroids(2, fixture.centroids.data());
                EXPECT_TRUE(added.is_trained());
                const auto labels = added.add(
                    fixture.data.data(),
                    kCount,
                    fixture.cluster_ids.data(),
                    fast_quantization,
                    1
                );
                ASSERT_EQ(labels.size(), kCount);
                for (size_t i = 0; i < kCount; ++i) {
                    EXPECT_EQ(labels[i], i);
                }
                EXPECT_TRUE(saved_bytes(added, path) == expected);
            }
        }
    }
}

// With one thread, a saved and reloaded index continues exactly as the original: the
// level of each new point depends only on the seed and its label.
TEST(HnswAddTest, SerialAddAfterLoadMatchesAddWithoutSaving) {
    constexpr size_t kBuilt = 128;
    constexpr size_t kFirst = 64;
    constexpr size_t kSecond = 64;
    constexpr size_t kTotal = kBuilt + kFirst + kSecond;
    TrainFixture fixture(kTotal, 59);
    const rabitq_test::TempFile middle_file("rabitq_hnsw_serial_middle.index");
    const rabitq_test::TempFile final_file("rabitq_hnsw_serial_final.index");
    const auto* first = fixture.data.data() + (kBuilt * AddFixture::kDim);
    const auto* second = first + (kFirst * AddFixture::kDim);

    // Built by construct, or by set_centroids and a first add into the empty graph.
    for (const bool first_add : {false, true}) {
        SCOPED_TRACE(first_add ? "first add" : "construct");
        HierarchicalNSW index(kTotal, AddFixture::kDim, 4, 8, 50, 31);
        if (first_add) {
            index.set_centroids(2, fixture.centroids.data());
            index.add(fixture.data.data(), kBuilt, fixture.cluster_ids.data(), false, 1);
        } else {
            auto cluster_ids = fixture.cluster_ids;
            index.construct(
                2,
                fixture.centroids.data(),
                kBuilt,
                fixture.data.data(),
                cluster_ids.data(),
                1
            );
        }
        index.add(first, kFirst, fixture.cluster_ids.data(), false, 1);
        index.save(middle_file.path().c_str());
        index.add(second, kSecond, fixture.cluster_ids.data(), false, 1);
        const auto expected = saved_bytes(index, final_file.path());

        HierarchicalNSW loaded;
        loaded.load(middle_file.path().c_str());
        loaded.add(second, kSecond, fixture.cluster_ids.data(), false, 1);
        EXPECT_TRUE(saved_bytes(loaded, final_file.path()) == expected);
    }
}

// A file from a release that did not record the seed chooses the levels of new points
// with seed 100, before and after a save that still records no seed.
TEST(HnswAddTest, SeedlessFilesDrawNewLevelsWithSeed100) {
    constexpr size_t kAdded = 32;
    const auto path =
        std::filesystem::path(RABITQ_TEST_FIXTURE_ROOT) / "v0.8.3" / "hnsw1_l2.index";
    HierarchicalNSW index;
    index.load(path.string().c_str());
    ASSERT_FALSE(index.seed().has_value());
    const size_t stored = index.num_stored_points();
    const size_t dim = index.dimension();
    index.resize(stored + (2 * kAdded));

    std::mt19937 generator(61);
    std::uniform_real_distribution<float> distribution(-1, 1);
    std::vector<float> data((stored + (2 * kAdded)) * dim);
    for (auto& value : data) {
        value = distribution(generator);
    }
    const auto* first = data.data() + (stored * dim);
    const auto* second = first + (kAdded * dim);
    const rabitq_test::TempFile middle_file("rabitq_hnsw_seedless_middle.index");
    const rabitq_test::TempFile final_file("rabitq_hnsw_seedless_final.index");
    index.add(first, kAdded, nullptr, false, 1);
    index.save(middle_file.path().c_str());
    index.add(second, kAdded, nullptr, false, 1);
    const auto expected = saved_bytes(index, final_file.path());

    HierarchicalNSW loaded;
    loaded.load(middle_file.path().c_str());
    EXPECT_FALSE(loaded.seed().has_value());
    loaded.add(second, kAdded, nullptr, false, 1);
    EXPECT_TRUE(saved_bytes(loaded, final_file.path()) == expected);

    // A new index with seed 100 and the file's M gives the same labels the same levels.
    HierarchicalNSW seeded(data.size() / dim, dim, 1, index.M(), 64, 100);
    std::vector<float> centroid(dim, 0.0F);
    std::vector<PID> cluster_ids(data.size() / dim, 0);
    seeded.construct(
        1, centroid.data(), data.size() / dim, data.data(), cluster_ids.data(), 1
    );
    size_t upper = 0;
    for (size_t label = stored; label < data.size() / dim; ++label) {
        const auto id = static_cast<PID>(label);
        EXPECT_EQ(HnswTestAccess::level(loaded, id), HnswTestAccess::level(seeded, id))
            << label;
        upper += HnswTestAccess::level(seeded, id) > 0 ? 1 : 0;
    }
    EXPECT_GT(upper, 0U);
}

// An index over every fixture point with M = 8: construct links the first
// `constructed` points and add the rest.
std::unique_ptr<HierarchicalNSW> build_levels(
    const AddFixture& fixture, size_t threads, size_t constructed, size_t seed
) {
    const size_t count = fixture.cluster_ids.size();
    auto index = std::make_unique<HierarchicalNSW>(count, AddFixture::kDim, 1, 8, 32, seed);
    auto cluster_ids = fixture.cluster_ids;
    index->construct(
        1,
        fixture.centroid.data(),
        constructed,
        fixture.data.data(),
        cluster_ids.data(),
        threads
    );
    if (constructed < count) {
        index->add(
            fixture.data.data() + (constructed * AddFixture::kDim),
            count - constructed,
            fixture.cluster_ids.data(),
            false,
            threads
        );
    }
    return index;
}

// Construct and a first add take levels on the exact path, later adds on the quantized
// path; both give a label the same level, also after a save and load in between, and
// the seed changes it.
TEST(HnswConstructionTest, LevelsDependOnlyOnTheSeedAndLabel) {
    constexpr size_t kCount = 1024;
    AddFixture fixture(kCount, 67);
    const auto exact = build_levels(fixture, 1, kCount, 9);
    const auto quantized = build_levels(fixture, 1, 1, 9);
    const auto reseeded = build_levels(fixture, 1, kCount, 10);

    HierarchicalNSW reloaded;
    {
        const rabitq_test::TempFile path_file("rabitq_hnsw_levels_reloaded.index");
        // Saving needs a stored point, so construct one before reloading.
        HierarchicalNSW one(kCount, AddFixture::kDim, 1, 8, 32, 9);
        auto cluster_ids = fixture.cluster_ids;
        one.construct(
            1, fixture.centroid.data(), 1, fixture.data.data(), cluster_ids.data(), 1
        );
        one.save(path_file.path().c_str());
        reloaded.load(path_file.path().c_str());
    }
    reloaded.add(
        fixture.data.data() + AddFixture::kDim,
        kCount - 1,
        fixture.cluster_ids.data(),
        false,
        1
    );
    size_t upper = 0;
    size_t changed = 0;
    for (size_t label = 0; label < kCount; ++label) {
        const auto id = static_cast<PID>(label);
        const int expected = HnswTestAccess::level(*exact, id);
        EXPECT_EQ(HnswTestAccess::level(*quantized, id), expected) << label;
        EXPECT_EQ(HnswTestAccess::level(reloaded, id), expected) << label;
        upper += expected > 0 ? 1 : 0;
        changed += HnswTestAccess::level(*reseeded, id) != expected ? 1 : 0;
    }
    EXPECT_GT(upper, 0U);
    EXPECT_GT(changed, 0U);
}

// Threads change the links but not the level of each label, on either path.
TEST(HnswConstructionTest, LevelsDoNotDependOnThreads) {
    if (total_threads() < 2) {
        GTEST_SKIP() << "needs at least two threads";
    }
    constexpr size_t kCount = 1024;
    AddFixture fixture(kCount, 67);
    const auto serial = build_levels(fixture, 1, kCount, 9);
    const auto parallel = build_levels(fixture, 4, kCount, 9);
    const auto quantized = build_levels(fixture, 4, 1, 9);
    for (size_t label = 0; label < kCount; ++label) {
        const auto id = static_cast<PID>(label);
        const int expected = HnswTestAccess::level(*serial, id);
        EXPECT_EQ(HnswTestAccess::level(*parallel, id), expected) << label;
        EXPECT_EQ(HnswTestAccess::level(*quantized, id), expected) << label;
    }
}

TEST(HnswTrainTest, ReplacesCentroidsOnlyWhileEmpty) {
    constexpr size_t kCount = 96;
    TrainFixture fixture(kCount, 107);
    const auto cp = default_training_parameters(METRIC_L2, 7);
    auto second = fixture.centroids;
    std::reverse(second.begin(), second.end());
    const rabitq_test::TempFile path_file("rabitq_hnsw_retrain.index");
    const std::string& path = path_file.path();

    HierarchicalNSW index(kCount, AddFixture::kDim, 4, 8, 50);
    index.set_centroids(2, fixture.centroids.data());
    index.train(4, kCount, fixture.data.data(), cp);
    EXPECT_EQ(index.num_clusters(), 4U);
    index.set_centroids(2, second.data());
    HierarchicalNSW reference(kCount, AddFixture::kDim, 4, 8, 50);
    reference.set_centroids(2, second.data());
    index.add(fixture.data.data(), kCount, nullptr, false, 1);
    reference.add(fixture.data.data(), kCount, nullptr, false, 1);
    // Only the last centroids remain.
    const auto saved = saved_bytes(index, path);
    EXPECT_TRUE(saved_bytes(reference, path) == saved);

    HierarchicalNSW loaded;
    loaded.load(path.c_str());
    for (HierarchicalNSW* holder : {&index, &loaded}) {
        try {
            holder->train(2, kCount, fixture.data.data(), cp);
            FAIL() << "training an index with points succeeded";
        } catch (const std::logic_error& error) {
            EXPECT_STREQ(error.what(), "HNSW cannot retrain an index with points");
        }
        try {
            holder->set_centroids(2, fixture.centroids.data());
            FAIL() << "replacing the centroids of an index with points succeeded";
        } catch (const std::logic_error& error) {
            EXPECT_STREQ(
                error.what(), "HNSW cannot replace the centroids of an index with points"
            );
        }
        EXPECT_TRUE(saved_bytes(*holder, path) == saved);
    }
}

TEST(HnswTrainTest, RejectsInvalidCentroidsAndTrainingDataWithoutChangingState) {
    constexpr size_t kCount = 64;
    TrainFixture fixture(kCount, 109);
    auto bad_centroids = fixture.centroids;
    bad_centroids[3] = std::numeric_limits<float>::quiet_NaN();
    auto bad_points = fixture.data;
    bad_points[5] = std::numeric_limits<float>::infinity();
    const auto cp = default_training_parameters(METRIC_L2, 7);
    auto bad_cp = cp;
    bad_cp.niter = 0;
    const float* data = fixture.data.data();

    HierarchicalNSW index(kCount, AddFixture::kDim, 4, 8, 50);
    const auto expect_rejected = [&] {
        for (const size_t count : {size_t{0}, buffer::kSearchBufferMaxPointCount + 1}) {
            try {
                index.set_centroids(count, fixture.centroids.data());
                FAIL() << "setting " << count << " centroids succeeded";
            } catch (const std::invalid_argument& error) {
                EXPECT_STREQ(error.what(), "HNSW cluster count is out of range");
            }
            EXPECT_THROW(index.train(count, kCount, data, cp), std::invalid_argument);
        }
        EXPECT_THROW(index.set_centroids(2, nullptr), std::invalid_argument);
        EXPECT_THROW(index.set_centroids(2, bad_centroids.data()), std::invalid_argument);
        EXPECT_THROW(index.train(2, kCount, nullptr, cp), std::invalid_argument);
        try {
            index.train(kCount + 1, kCount, data, cp);
            FAIL() << "training with fewer points than clusters succeeded";
        } catch (const std::invalid_argument& error) {
            EXPECT_STREQ(error.what(), "HNSW training needs at least num_clusters points");
        }
        EXPECT_THROW(index.train(2, kCount, bad_points.data(), cp), std::invalid_argument);
        EXPECT_THROW(index.train(2, kCount, data, bad_cp), std::invalid_argument);
    };
    expect_rejected();
    EXPECT_FALSE(index.is_trained());

    index.set_centroids(2, fixture.centroids.data());
    const auto before = HnswTestAccess::centroids(index);
    expect_rejected();
    // A rejected first add also keeps the centroids.
    EXPECT_THROW(
        index.add(bad_points.data(), kCount, nullptr, false, 1), std::invalid_argument
    );
    EXPECT_EQ(index.num_clusters(), 2U);
    EXPECT_EQ(index.num_stored_points(), 0U);
    EXPECT_EQ(HnswTestAccess::centroids(index), before);

    HierarchicalNSW uninitialized;
    EXPECT_THROW(
        uninitialized.set_centroids(2, fixture.centroids.data()), std::logic_error
    );
    EXPECT_THROW(uninitialized.train(2, kCount, data, cp), std::logic_error);
}

TEST(HnswTrainTest, TrainsRaBitQKMeansCentroidsAndSearchesAfterAdd) {
    constexpr size_t kCount = 256;
    constexpr size_t kNumClusters = 4;
    TrainFixture fixture(kCount, 113);
    auto cp = default_training_parameters(METRIC_L2, 7);
    cp.num_threads = 1;

    HierarchicalNSW index(kCount, AddFixture::kDim, 4, 8, 50);
    index.train(kNumClusters, kCount, fixture.data.data(), cp);
    EXPECT_TRUE(index.is_trained());
    EXPECT_EQ(index.num_points(), 0U);

    rabitqkmeans::RaBitQKMeans kmeans(AddFixture::kDim, kNumClusters, cp);
    kmeans.train(kCount, fixture.data.data());
    HierarchicalNSW expected(kCount, AddFixture::kDim, 4, 8, 50);
    expected.set_centroids(kNumClusters, kmeans.centroids.data());
    EXPECT_EQ(HnswTestAccess::centroids(index), HnswTestAccess::centroids(expected));

    // Several threads link the first batch; results then need not be reproducible.
    index.add(fixture.data.data(), kCount, nullptr, false, 4);
    EXPECT_EQ(index.num_points(), kCount);
    const auto results = index.search(fixture.data.data(), kCount, 1, 64, 1);
    size_t found = 0;
    for (size_t i = 0; i < kCount; ++i) {
        found += !results[i].empty() && results[i][0].second == i;
    }
    EXPECT_GE(found, kCount * 95 / 100);
}

}  // namespace
}  // namespace rabitqlib::hnsw

TEST(HnswPaddingTest, TailDimensionsMatchEveryAvailableSearchBackend) {
    using namespace rabitqlib;
    using namespace rabitqlib::hnsw;
    constexpr size_t kCount = 24;
    using Search = decltype(&hnsw::detail::search_knn_sorted_generic);
    std::vector<Search> backends{hnsw::detail::search_knn_sorted};
#if defined(__x86_64__) || defined(_M_X64)
    if (cpu::has_avx2()) {
        backends.push_back(hnsw::detail::search_knn_sorted_avx2);
    }
    if (cpu::has_avx512_core()) {
        backends.push_back(hnsw::detail::search_knn_sorted_avx512_core);
    }
    if (cpu::has_avx512_popcnt()) {
        backends.push_back(hnsw::detail::search_knn_sorted_avx512_popcnt);
    }
#endif
#if defined(__aarch64__) || defined(_M_ARM64)
    if (cpu::has_neon()) {
        backends.push_back(hnsw::detail::search_knn_sorted_neon);
    }
#endif
    for (size_t dim : {64U, 96U, 128U, 160U, 256U, 544U, 576U}) {
        std::mt19937 random(642);
        std::uniform_real_distribution<float> value(-1, 1);
        std::vector<float> data(kCount * dim), centroid(dim, 0), query(dim);
        for (auto& x : data) {
            x = value(random);
        }
        for (auto& x : query) {
            x = value(random);
        }
        for (auto metric : {METRIC_L2, METRIC_IP}) {
            for (size_t bits = 1; bits <= 9; ++bits) {
                SCOPED_TRACE(dim);
                SCOPED_TRACE(bits);
                SCOPED_TRACE(metric);
                std::vector<PID> clusters(kCount, 0);
                HierarchicalNSW index(kCount, dim, bits, 8, kCount, 42, metric);
                index.construct(
                    1, centroid.data(), kCount - 4, data.data(), clusters.data(), 1, true
                );
                // Insertion reconstructs stored sign/extra-bit tails before linking.
                index.add(data.data() + (kCount - 4) * dim, 4, clusters.data(), true, 1);
                // backends[0] is the dispatched entry point that batch search uses.
                const auto reference =
                    hnsw::detail::search_knn_sorted_generic(index, query.data(), 5, kCount);
                for (auto search : backends) {
                    const auto& expected = reference;
                    auto actual = search(index, query.data(), 5, kCount);
                    ASSERT_EQ(actual.size(), expected.size());
                    for (size_t i = 0; i < expected.size(); ++i) {
                        EXPECT_EQ(actual[i].second, expected[i].second);
                        EXPECT_NEAR(
                            actual[i].first,
                            expected[i].first,
                            2e-5F * std::max(1.0F, std::abs(expected[i].first))
                        );
                    }
                }
            }
        }
    }
}

TEST(HnswSearchTest, ConcurrentCallsKeepIndependentSearchWindows) {
    using namespace rabitqlib;
    constexpr size_t kCount = 129, kDim = 65, kNumQueries = 13, kTopK = 5;
    std::mt19937 random(314);
    std::normal_distribution<float> value;
    std::vector<float> data(kCount * kDim), queries(kNumQueries * kDim), centroid(kDim, 0);
    for (auto& x : data) {
        x = value(random);
    }
    for (auto& x : queries) {
        x = value(random);
    }
    for (auto metric : {METRIC_L2, METRIC_IP}) {
        for (size_t bits : {1U, 4U, 9U}) {
            SCOPED_TRACE(metric);
            SCOPED_TRACE(bits);
            std::vector<PID> clusters(kCount, 0);
            hnsw::HierarchicalNSW index(kCount, kDim, bits, 8, 64, 42, metric);
            index.construct(
                1, centroid.data(), kCount, data.data(), clusters.data(), 1, true
            );
            const auto narrow = index.search(queries.data(), kNumQueries, kTopK, kTopK, 1);
            const auto wide = index.search(queries.data(), kNumQueries, kTopK, 96, 1);
            std::promise<void> start;
            const auto ready = start.get_future().share();
            const auto run = [&](size_t ef, size_t threads, const auto& expected) {
                ready.wait();
                for (size_t i = 0; i < 16; ++i) {
                    if (index.search(queries.data(), kNumQueries, kTopK, ef, threads) !=
                        expected) {
                        return false;
                    }
                }
                return true;
            };
            auto first =
                std::async(std::launch::async, [&] { return run(kTopK, 1, narrow); });
            auto second = std::async(std::launch::async, [&] { return run(96, 2, wide); });
            start.set_value();
            EXPECT_TRUE(first.get());
            EXPECT_TRUE(second.get());
        }
    }
}

TEST(HnswSearchTest, BufferSearchMatchesNestedResultsAndPads) {
    using namespace rabitqlib;
    // k exceeds the point count, so every query leaves slots to pad.
    constexpr size_t kCount = 40, kDim = 64, kNumQueries = 3, kTopK = 50;
    std::mt19937 random(5);
    std::normal_distribution<float> value;
    std::vector<float> queries(kNumQueries * kDim), centroid(kDim, 0.0F);
    for (auto& x : queries) {
        x = value(random);
    }
    // Identical points tie on distance; ties are ordered by label.
    for (const bool tied : {false, true}) {
        SCOPED_TRACE(tied);
        std::vector<float> data(kCount * kDim, 0.5F);
        if (!tied) {
            for (auto& x : data) {
                x = value(random);
            }
        }
        std::vector<PID> clusters(kCount, 0);
        hnsw::HierarchicalNSW index(kCount, kDim, 4, 8, 64, 42);
        index.construct(1, centroid.data(), kCount, data.data(), clusters.data(), 1);

        const auto nested = index.search(queries.data(), kNumQueries, kTopK, 0, 1);
        std::vector<Id> ids(kNumQueries * kTopK, 7);
        std::vector<float> distances(ids.size(), -1.0F);
        index.search(
            queries.data(), kNumQueries, kTopK, 0, 2, ids.data(), distances.data()
        );
        for (size_t i = 0; i < kNumQueries; ++i) {
            SCOPED_TRACE(i);
            const auto& found = nested[i];
            ASSERT_FALSE(found.empty());
            ASSERT_LT(found.size(), kTopK);
            for (size_t j = 0; j < kTopK; ++j) {
                const size_t slot = (i * kTopK) + j;
                if (j < found.size()) {
                    EXPECT_EQ(ids[slot], static_cast<Id>(found[j].second));
                    EXPECT_EQ(distances[slot], found[j].first);
                } else {
                    EXPECT_EQ(ids[slot], kNoId);
                    EXPECT_EQ(distances[slot], std::numeric_limits<float>::infinity());
                }
                if (j + 1 < found.size()) {
                    EXPECT_TRUE(
                        distances[slot] < distances[slot + 1] ||
                        (distances[slot] == distances[slot + 1] &&
                         ids[slot] < ids[slot + 1])
                    );
                }
            }
        }

        std::vector<Id> ids_only(ids.size(), 7);
        index.search(queries.data(), kNumQueries, kTopK, 0, 1, ids_only.data(), nullptr);
        EXPECT_EQ(ids_only, ids);
    }

    std::vector<float> data(kCount * kDim, 0.5F);
    std::vector<PID> clusters(kCount, 0);
    hnsw::HierarchicalNSW index(kCount, kDim, 4, 8, 64, 42);
    index.construct(1, centroid.data(), kCount, data.data(), clusters.data(), 1);
    EXPECT_NO_THROW(index.search(queries.data(), 0, kTopK, 0, 1, nullptr, nullptr));
    try {
        index.search(queries.data(), 1, kTopK, 0, 1, nullptr, nullptr);
        FAIL() << "null ids accepted";
    } catch (const std::invalid_argument& error) {
        EXPECT_STREQ(error.what(), "HNSW search ids must not be null");
    }
    Id id = 0;
    try {
        index.search(
            queries.data(),
            std::numeric_limits<size_t>::max() / sizeof(Id),
            2,
            0,
            1,
            &id,
            nullptr
        );
        FAIL() << "oversized batch accepted";
    } catch (const std::length_error& error) {
        EXPECT_STREQ(error.what(), "HNSW query batch is too large");
    }
}

TEST(HnswSearchValidationTest, RejectsZeroKBeforeParallelSearch) {
    using namespace rabitqlib;
    std::vector<float> data(128, 0.5F), center(64, 0.0F);
    PID clusters[2] = {0, 0};
    hnsw::HierarchicalNSW index(2, 64, 4, 2, 16, 100);
    index.construct(1, center.data(), 2, data.data(), clusters, 1, false);
    for (const size_t threads : {1U, 4U}) {
        for (const size_t count : {0U, 1U, 2U}) {
            try {
                index.search(data.data(), count, 0, 10, threads);
                FAIL() << "zero k must be rejected";
            } catch (const std::invalid_argument& error) {
                EXPECT_STREQ(error.what(), "HNSW k must be greater than zero");
            }
        }
    }
    EXPECT_EQ(index.search(data.data(), 1, 1, 10, 1)[0].size(), 1U);
}
