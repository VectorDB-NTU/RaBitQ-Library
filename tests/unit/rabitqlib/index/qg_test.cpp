#include "qg.hpp"

#include <gtest/gtest.h>
#include <omp.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <cfenv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <ios>
#include <limits>
#include <map>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include "cosine.hpp"
#include "estimator_backends.hpp"
#include "exact_nn.hpp"
#include "format2_file.hpp"
#include "pipnn.hpp"
#include "qg_builder.hpp"
#include "rabitqlib/core/data_layout.hpp"
#include "rabitqlib/core/metric.hpp"
#include "rabitqlib/core/rotator.hpp"
#include "rabitqlib/fastscan/data_layout.hpp"
#include "rabitqlib/fastscan/detail/estimator_dispatch.hpp"
#include "rabitqlib/fastscan/detail/lut.hpp"
#include "rabitqlib/fastscan/encoder.hpp"
#include "rabitqlib/fastscan/estimator.hpp"
#include "rabitqlib/fastscan/pack_codes.hpp"
#include "rabitqlib/fastscan/query.hpp"
#include "rabitqlib/index/format_error.hpp"
#include "rabitqlib/index/symqg_index.hpp"
#include "rabitqlib/index/types.hpp"
#include "rabitqlib/utils/cpu_features.hpp"
#include "rabitqlib/utils/input_checks.hpp"
#include "rabitqlib/utils/space.hpp"
#include "rabitqlib/utils/tools.hpp"
#include "search_buffer.hpp"
#include "temp_file.hpp"
#include "visited_set.hpp"

namespace rabitqlib::symqg {
struct QGConstructionTestAccess {
    static QGBuildKey build_key() { return QGBuildKey(); }

    static void check_search_scratch(QGBuilder& builder) {
        for (auto& worker : builder.workers_) {
            worker.pruned.clear();
        }
        builder.search_new_neighbors();
        for (const auto& worker : builder.workers_) {
            EXPECT_TRUE(worker.pruned.empty());
        }
    }

    static CandidateList record_collinear_prune(QGBuilder& builder) {
        CandidateList pool;
        for (PID id = 1; id < builder.num_points_; ++id) {
            pool.emplace_back(id, build_distance(builder, 0, id));
        }
        CandidateList result;
        CandidateList recorded;
        builder.heuristic_prune(pool, result, &recorded);
        EXPECT_EQ(result.size(), 1U);
        return recorded;
    }

    static void prepare_reverse_fan_in(QGBuilder& builder) {
        for (auto& row : builder.new_neighbors_) {
            row.clear();
        }
        for (PID id = 1; id < builder.num_points_; ++id) {
            builder.new_neighbors_[id].emplace_back(0, build_distance(builder, id, 0));
        }
    }

    static void reverse_prune(QGBuilder& builder, bool record) {
        builder.add_reverse_edges(record);
    }
    static const CandidateList& reverse_pool(QGBuilder& builder, PID id) {
        return builder.reverse_buffer_[id];
    }

    static void use_legacy_padding(QuantizedGraph<float>& graph) {
        graph.padded_dim_ = round_up_to_multiple(graph.dim_, 64);
        graph.initialize(graph.rotator_->type(), true);
    }
    // Pending neighbor scores that differ from the distance at the current positions.
    static size_t stale_scores(QGBuilder& builder) {
        size_t stale = 0;
        for (PID id = 0; id < builder.num_points_; ++id) {
            for (const auto& neighbor : builder.new_neighbors_[id]) {
                const float current = build_distance(builder, id, neighbor.id);
                if (std::abs(neighbor.distance - current) >
                    1e-4F * std::max(1.0F, std::abs(current))) {
                    ++stale;
                }
            }
        }
        return stale;
    }
    static float build_distance(QGBuilder& builder, PID source_id, PID target_id) {
        QGBuilder::BuildQuery query(builder.qg_, builder.build_cache());
        query.reset(source_id);
        return query.distance_to(target_id);
    }
    static CandidateList probe_pruned_edges(
        QGBuilder& builder,
        const CandidateList& current,
        const CandidateList& pruned,
        float threshold
    ) {
        CandidateList result;
        builder.add_pruned_edges(current, pruned, result, threshold);
        return result;
    }
    static std::array<size_t, 3> check_refinement_endpoint(
        QGBuilder& builder, float cosine, bool duplicate_id
    ) {
        // Identical current vectors make every pair use the same cosine. Choose
        // radial scores from the graph's own distance, including quantized modes.
        const float radial = build_distance(builder, 32, 1) / (2.0F * (1.0F - cosine));
        EXPECT_GT(radial, 0.0F);
        CandidateList current;
        for (PID id = 1; id < 32; ++id) {
            current.emplace_back(id, radial);
        }
        CandidateList pruned{AnnCandidate<float>(duplicate_id ? 1 : 32, radial)};
        float left = 0.5F;
        float right = 1.0F;
        size_t successful = 0;
        size_t unsuccessful = 0;
        bool last_successful = false;
        for (size_t iteration = 0; iteration < kMaxBsIter; ++iteration) {
            const float mid = (left + right) / 2.0F;
            const auto probe = probe_pruned_edges(builder, current, pruned, mid);
            last_successful = probe.size() == 32;
            if (last_successful) {
                ++successful;
                right = mid;
            } else {
                ++unsuccessful;
                left = mid;
            }
        }
        // The original algorithm always reevaluates the final right endpoint.
        auto expected = probe_pruned_edges(builder, current, pruned, right);
        if (expected.size() < 32) {
            // Only one slot is missing; independently reproduce its seeded choice.
            std::mt19937 random(builder.seed_ ^ 0x80000000U);
            std::uniform_int_distribution<PID> distribution(
                0, static_cast<PID>(builder.num_points_) - 1
            );
            PID selected = 0;
            do {
                selected = distribution(random);
            } while (selected < 32);
            expected.emplace_back(selected, build_distance(builder, 0, selected));
        }
        builder.new_neighbors_[0] = current;
        builder.workers_[0].pruned = pruned;
        builder.complete_degree(0, builder.workers_[0]);
        const auto& actual = builder.new_neighbors_[0];
        EXPECT_EQ(actual.size(), expected.size());
        for (size_t i = 0; i < std::min(actual.size(), expected.size()); ++i) {
            EXPECT_EQ(actual[i].id, expected[i].id);
            uint32_t actual_bits = 0;
            uint32_t expected_bits = 0;
            std::memcpy(&actual_bits, &actual[i].distance, sizeof(actual_bits));
            std::memcpy(&expected_bits, &expected[i].distance, sizeof(expected_bits));
            EXPECT_EQ(actual_bits, expected_bits);
        }
        return {successful, unsuccessful, static_cast<size_t>(last_successful)};
    }

    static void disconnect(QuantizedGraph<float>& graph) {
        for (PID i = 0; i < 66; ++i) {
            std::vector<PID> row;
            for (PID j = (i / 33) * 33; j < (i / 33 + 1) * 33; ++j) {
                if (i != j) {
                    row.push_back(j);
                }
            }
            update(graph, i, row);
        }
    }

    static auto rows(const QuantizedGraph<float>& graph) {
        std::vector<char> result;
        for (PID id = 0; id < graph.max_elements_; ++id) {
            const char* row = graph.get_quantized_vector(id);
            result.insert(result.end(), row, row + graph.record_bytes_);
        }
        return result;
    }
    // Rows a builder would write at data for graph's current edges.
    static std::vector<char> rows_encoded_at(
        const QuantizedGraph<float>& graph,
        const std::vector<float>& data,
        MetricType metric
    ) {
        QuantizedGraph<float> expected(
            graph.max_elements_,
            graph.dim_,
            graph.max_degree_,
            metric,
            graph.rotator_->type(),
            0,
            graph.seed_
        );
        const auto centroid =
            compute_centroid(data.data(), graph.max_elements_, graph.dim_, 1);
        expected.set_build_vectors(QGBuildKey(), centroid.data(), data.data(), 1);
        const size_t padded = expected.padded_dim_;
        for (PID id = 0; id < graph.max_elements_; ++id) {
            const auto row = graph.get_neighbors(id);
            std::vector<PID> ids(graph.max_degree_);
            for (size_t j = 0; j < ids.size(); ++j) {
                ids[j] = row[j];
            }
            std::vector<float> rotated((ids.size() + 1) * padded);
            for (size_t j = 0; j < ids.size(); ++j) {
                expected.rotated_row(ids[j], rotated.data() + j * padded);
            }
            expected.rotated_row(id, rotated.data() + ids.size() * padded);
            expected.encode_neighbors(
                QGBuildKey(), id, ids, rotated.data(), rotated.data() + ids.size() * padded
            );
        }
        return rows(expected);
    }
    static std::vector<PID> neighbor_ids(const QuantizedGraph<float>& graph) {
        std::vector<PID> result;
        for (PID id = 0; id < graph.max_elements_; ++id) {
            const auto row = graph.get_neighbors(id);
            for (size_t slot = 0; slot < graph.max_degree_; ++slot) {
                result.push_back(row[slot]);
            }
        }
        return result;
    }
    static void fill_storage(QuantizedGraph<float>& graph, float value) {
        std::fill(graph.data_.begin(), graph.data_.end(), value);
    }
    static void check_contiguous_rows(QuantizedGraph<float>& graph) {
        const size_t vector_bytes =
            graph.is_quantized()
                ? ExDataMap<float>::data_bytes(graph.padded_dim_, graph.quantization_bits_)
                : graph.dim_ * sizeof(float);
        const size_t batch_bytes = QGBatchDataMap<float>::data_bytes(graph.padded_dim_) *
                                   (graph.max_degree_ / fastscan::kBatchSize);
        const size_t row_bytes =
            vector_bytes + batch_bytes + (graph.max_degree_ * sizeof(PID));
        const char* base = graph.get_row_data(0);
        for (PID id = 0; id < graph.max_elements_; ++id) {
            const char* row = graph.get_row_data(id);
            EXPECT_EQ(row, base + (id * row_bytes));
            EXPECT_EQ(graph.get_batch_data(id), row + vector_bytes);
            if (graph.is_quantized()) {
                EXPECT_EQ(graph.get_quantized_vector(id), row);
            } else {
                EXPECT_EQ(reinterpret_cast<const char*>(graph.get_vector(id)), row);
                graph.get_vector(id)[graph.dim_ - 1] = static_cast<float>(id);
            }
            graph.get_neighbors(id)[0] = id;
            PID stored_id = kPidMax;
            std::memcpy(&stored_id, row + vector_bytes + batch_bytes, sizeof(stored_id));
            EXPECT_EQ(stored_id, id);
        }
        if (!graph.is_quantized()) {
            for (PID id = 0; id < graph.max_elements_; ++id) {
                EXPECT_FLOAT_EQ(
                    graph.get_vector(id)[graph.dim_ - 1], static_cast<float>(id)
                );
            }
        }
    }

    static QGBuilder from_graph(
        QuantizedGraph<float>& graph,
        uint32_t ef,
        const float* data,
        const std::vector<size_t>& offsets,
        const std::vector<PID>& neighbors,
        size_t threads
    ) {
        QGBuilder builder(graph, ef, threads);
        builder.initialize_seed(data, offsets, neighbors);
        return builder;
    }
    static auto codes(const QuantizedGraph<float>& graph) {
        std::vector<char> result;
        for (PID id = 0; id < graph.max_elements_; ++id) {
            const char* code = graph.is_quantized()
                                   ? graph.get_quantized_vector(id)
                                   : reinterpret_cast<const char*>(graph.get_vector(id));
            result.insert(result.end(), code, code + graph.batch_data_offset_);
        }
        return result;
    }
    static const auto& neighbors(const QGBuilder& builder) {
        return builder.new_neighbors_;
    }
    static const auto& degrees(const QGBuilder& builder) { return builder.degrees_; }
    static void set_degrees(QGBuilder& builder, uint32_t degree) {
        std::fill(builder.degrees_.begin(), builder.degrees_.end(), degree);
    }
    static void retain_seed_scores(QGBuilder& builder) {
        auto& graph = builder.qg_;
        for (PID i = 0; i < builder.num_points_; ++i) {
            QGBuilder::BuildQuery query(graph);
            query.reset(i);
            for (size_t j = 0; j < builder.degrees_[i]; ++j) {
                const PID id = graph.get_neighbors(i)[j];
                builder.new_neighbors_[i].emplace_back(id, query.distance_to(id));
            }
        }
    }
    static void search(QGBuilder& builder) { builder.search_new_neighbors(); }
    static auto encoded_neighbors(const QuantizedGraph<float>& graph, PID id) {
        return graph.get_neighbors(id);
    }
    static void set_encoded_neighbor(
        QuantizedGraph<float>& graph, PID source, size_t lane, PID target
    ) {
        graph.get_neighbors(source)[lane] = target;
    }
    static void copy_vectors(
        QuantizedGraph<float>& graph, const float* data, size_t threads
    ) {
        graph.copy_vectors(data, threads);
    }
    static void update(
        QuantizedGraph<float>& graph, PID source, const std::vector<PID>& neighbors
    ) {
        const size_t dim = graph.padded_dim_;
        std::vector<float> rotated((neighbors.size() + 1) * dim);
        QGBuilder::BuildQuery query(graph);
        for (size_t i = 0; i < neighbors.size(); ++i) {
            query.reset(neighbors[i]);
            std::copy_n(query.rotated_query(), dim, rotated.data() + i * dim);
        }
        query.reset(source);
        std::copy_n(query.rotated_query(), dim, rotated.data() + neighbors.size() * dim);
        graph.encode_neighbors(
            QGBuildKey(),
            source,
            neighbors,
            rotated.data(),
            rotated.data() + neighbors.size() * dim
        );
    }
    static void fill_batch_factors(QuantizedGraph<float>& graph, PID source, float value) {
        QGBatchDataMap<float> batch(graph.get_batch_data(source), graph.padded_dim_);
        std::fill_n(batch.f_add(), fastscan::kBatchSize, value);
        std::fill_n(batch.f_rescale(), fastscan::kBatchSize, value);
    }
    static std::pair<float, float> batch_factors(
        const QuantizedGraph<float>& graph, PID source, size_t lane
    ) {
        ConstQGBatchDataMap<float> batch(graph.get_batch_data(source), graph.padded_dim_);
        return {batch.f_add()[lane], batch.f_rescale()[lane]};
    }
    static std::array<double, 2> estimate(
        const QuantizedGraph<float>& graph, PID source, PID target
    ) {
        std::vector<float> query(graph.padded_dim_);
        graph.reconstruct_quantized_vector(source, query.data());
        ConstExDataMap<float> code(
            graph.get_quantized_vector(target), graph.padded_dim_, graph.quantization_bits_
        );
        const double midpoint = ((1U << graph.quantization_bits_) - 1) / 2.0;
        double dot = 0, add = code.f_add_ex(), magnitude = std::abs(add);
        for (size_t d = 0; d < query.size(); ++d) {
            const auto byte = graph.quantization_bits_ == 8
                                  ? code.ex_code()[d]
                                  : code.ex_code()[(d / 16) * 8 + d % 8];
            const auto value = graph.quantization_bits_ == 8
                                   ? byte
                                   : ((d % 16 < 8) ? byte & 15U : byte >> 4);
            dot += query[d] * (value - midpoint);
            // The existing kernel subtracts uncentered float sums; include both
            // operands in its rounding bound when the final distance is small.
            magnitude += std::abs(code.f_rescale_ex() * query[d]) * (value + midpoint);
            const double residual = static_cast<double>(query[d]) - graph.centroid_[d];
            const double term = graph.metric_.kernel() == METRIC_L2
                                    ? residual * residual
                                    : -static_cast<double>(query[d]) * graph.centroid_[d];
            add += term;
            magnitude += std::abs(term);
        }
        return {
            add + code.f_rescale_ex() * dot,
            8 * std::numeric_limits<float>::epsilon() * std::max(1.0, magnitude)};
    }
};

namespace {

TEST(QgConstructionTest, OnlyFinalReversePruningCompletesRowsWithoutWritingGraph) {
    constexpr size_t kCount = 400;
    constexpr size_t kDim = 64;
    std::vector<float> data(kCount * kDim, 0.0F);
    for (size_t i = 0; i < kCount; ++i) {
        data[i * kDim] = static_cast<float>(i + 1);
    }
    for (size_t threads : {1U, 4U}) {
        SCOPED_TRACE(threads);
        QuantizedGraph<float> graph(
            kCount, kDim, 32, METRIC_L2, RotatorType::FhtKacRotator, 0, 42
        );
        QGBuilder builder(graph, 64, data.data(), threads, QGInitialization::Random, 42);
        QGConstructionTestAccess::check_search_scratch(builder);

        // Collinear candidates must retain the first 300 occluded edges, in order.
        const auto recorded = QGConstructionTestAccess::record_collinear_prune(builder);
        ASSERT_EQ(recorded.size(), 300U);
        for (size_t i = 0; i < recorded.size(); ++i) {
            EXPECT_EQ(recorded[i].id, i + 2);
            EXPECT_FLOAT_EQ(recorded[i].distance, static_cast<float>((i + 2) * (i + 2)));
        }

        const auto original_graph = QGConstructionTestAccess::rows(graph);
        QGConstructionTestAccess::prepare_reverse_fan_in(builder);
        QGConstructionTestAccess::reverse_prune(builder, false);
        ASSERT_EQ(QGConstructionTestAccess::neighbors(builder)[0].size(), 1U);
        EXPECT_EQ(QGConstructionTestAccess::rows(graph), original_graph);

        QGConstructionTestAccess::prepare_reverse_fan_in(builder);
        QGConstructionTestAccess::reverse_prune(builder, true);
        const auto& rows = QGConstructionTestAccess::neighbors(builder);
        for (size_t id = 0; id < kCount; ++id) {
            ASSERT_EQ(rows[id].size(), 32U);
            std::vector<PID> ids;
            for (const auto& neighbor : rows[id]) {
                EXPECT_NE(neighbor.id, id);
                EXPECT_LT(neighbor.id, kCount);
                ids.push_back(neighbor.id);
            }
            std::sort(ids.begin(), ids.end());
            EXPECT_EQ(std::adjacent_find(ids.begin(), ids.end()), ids.end());
        }
        // At threshold1 collinear candidates fill row0 in distance order.
        for (size_t i = 0; i < rows[0].size(); ++i) {
            EXPECT_EQ(rows[0][i].id, i + 1);
            EXPECT_FLOAT_EQ(rows[0][i].distance, static_cast<float>((i + 1) * (i + 1)));
        }
        EXPECT_EQ(QGConstructionTestAccess::rows(graph), original_graph);
    }
}

TEST(QgConstructionTest, RefinementMatchesOriginalFinalEndpointAndSeededFallback) {
    constexpr size_t kDim = 65;
    constexpr size_t kCount = 65;
    std::vector<float> data(kCount * kDim, 0.0F);
    for (PID id = 1; id < 32; ++id) {
        data[id * kDim] = 1.0F;
    }
    data[32 * kDim + 1] = 1.0F;
    for (PID id = 33; id < kCount; ++id) {
        data[id * kDim + id % kDim] = 0.25F;
    }
    for (size_t bits : {0U, 4U, 8U}) {
        for (MetricType metric : {METRIC_L2, METRIC_IP}) {
            for (bool cache_vectors : {false, true}) {
                for (size_t threads : {1U, 4U}) {
                    SCOPED_TRACE(
                        ::testing::Message() << bits << "/" << static_cast<int>(metric)
                                             << "/" << cache_vectors << "/" << threads
                    );
                    QuantizedGraph<float> graph(
                        kCount, kDim, 32, metric, RotatorType::FhtKacRotator, bits, 42
                    );
                    QGBuilder builder(
                        graph,
                        32,
                        data.data(),
                        threads,
                        QGInitialization::Random,
                        42,
                        cache_vectors
                    );
                    // All probes succeed, ending at the final successful threshold.
                    EXPECT_EQ(
                        QGConstructionTestAccess::check_refinement_endpoint(
                            builder, 0.25F, false
                        ),
                        (std::array<size_t, 3>{5, 0, 1})
                    );
                    // A later failed probe must not replace the saved right endpoint.
                    EXPECT_EQ(
                        QGConstructionTestAccess::check_refinement_endpoint(
                            builder, 0.8F, false
                        ),
                        (std::array<size_t, 3>{2, 3, 0})
                    );
                    // Reuse the same worker after successful completion: no stale
                    // successful result may survive when every new probe fails.
                    // The previously untested endpoint 1.0 succeeds.
                    EXPECT_EQ(
                        QGConstructionTestAccess::check_refinement_endpoint(
                            builder, 0.9921875F, false
                        ),
                        (std::array<size_t, 3>{0, 5, 0})
                    );
                    // Duplicate IDs retain the existing early exit and seeded fill.
                    EXPECT_EQ(
                        QGConstructionTestAccess::check_refinement_endpoint(
                            builder, 0.8F, true
                        ),
                        (std::array<size_t, 3>{0, 5, 0})
                    );
                }
            }
        }
    }
}

TEST(QgConstructionTest, ZeroDenominatorsDecideBySign) {
    constexpr size_t kDim = 64;
    constexpr size_t kCount = 65;
    // Inner-product distances, 1 - dot: points 1 and 2 are at 1, points 1 and 3 at -1,
    // and points 2 and 4 at 0.
    std::vector<float> data(kCount * kDim, 0.0F);
    data[1 * kDim] = 1.0F;
    data[2 * kDim + 1] = 1.0F;
    data[3 * kDim] = 2.0F;
    data[4 * kDim + 1] = 1.0F;
    QuantizedGraph<float> graph(
        kCount, kDim, 32, METRIC_IP, RotatorType::FhtBlockRotator, 0, 42
    );
    QGBuilder builder(graph, 64, data.data(), 1, QGInitialization::Random, 42);
    ASSERT_EQ(QGConstructionTestAccess::build_distance(builder, 2, 1), 1.0F);
    ASSERT_EQ(QGConstructionTestAccess::build_distance(builder, 3, 1), -1.0F);
    ASSERT_EQ(QGConstructionTestAccess::build_distance(builder, 2, 4), 0.0F);

    struct Case {
        PID candidate;
        float neighbor_distance;
        float candidate_distance;
        bool occludes;
    };
    // The numerator is the sum of the two vertex distances minus the pair's distance.
    const std::array<Case, 6> cases{{
        // Denominator +0; numerator negative, zero, positive.
        {2, 0.0F, 0.5F, false},
        {2, 0.0F, 1.0F, false},
        {2, 0.0F, 1.5F, true},
        // Denominator -0, as one distance is negative; numerator as above.
        {3, -1.5F, 0.0F, true},
        {3, -1.0F, 0.0F, false},
        {3, -0.5F, 0.0F, false},
    }};
    for (const auto& test : cases) {
        SCOPED_TRACE(
            ::testing::Message() << test.neighbor_distance << '/' << test.candidate_distance
        );
        const auto result = QGConstructionTestAccess::probe_pruned_edges(
            builder,
            {AnnCandidate<float>(1, test.neighbor_distance)},
            {AnnCandidate<float>(test.candidate, test.candidate_distance)},
            0.75F
        );
        EXPECT_EQ(result.size(), test.occludes ? 1U : 2U);
    }

    // A neighbor at distance zero that does not occlude must not hide a later one
    // that does.
    const auto result = QGConstructionTestAccess::probe_pruned_edges(
        builder,
        {AnnCandidate<float>(1, 0.0F), AnnCandidate<float>(4, 0.5F)},
        {AnnCandidate<float>(2, 0.5F)},
        0.75F
    );
    EXPECT_EQ(result.size(), 2U);
}

// Inner-product distances of opposite signs have a negative product, whose square root
// is NaN. Such a pair does not occlude, as the NaN comparison decided before, and the
// check must not raise FE_INVALID or, where std::sqrt reports through errno, set EDOM.
TEST(QgConstructionTest, OppositeSignDistancesDoNotOcclude) {
    constexpr size_t kDim = 64;
    constexpr size_t kCount = 65;
    // Inner-product distance 1 - dot: points 1 and 2 are at 1.
    std::vector<float> data(kCount * kDim, 0.0F);
    data[1 * kDim] = 1.0F;
    data[2 * kDim + 1] = 1.0F;
    QuantizedGraph<float> graph(
        kCount, kDim, 32, METRIC_IP, RotatorType::FhtBlockRotator, 0, 42
    );
    QGBuilder builder(graph, 64, data.data(), 1, QGInitialization::Random, 42);
    ASSERT_EQ(QGConstructionTestAccess::build_distance(builder, 2, 1), 1.0F);

    // The numerator is 3 - 0.1 - 1 > 0. With the product clamped to zero, or its
    // magnitude used, the neighbor would occlude the candidate.
    std::feclearexcept(FE_ALL_EXCEPT);
    errno = 0;
    const auto result = QGConstructionTestAccess::probe_pruned_edges(
        builder, {AnnCandidate<float>(1, -0.1F)}, {AnnCandidate<float>(2, 3.0F)}, 0.75F
    );
    EXPECT_NE(errno, EDOM);
    EXPECT_EQ(std::fetestexcept(FE_INVALID), 0);
    EXPECT_EQ(result.size(), 2U);
}

// Mixed-norm inner-product data gives opposite-sign distance pairs during refinement.
// One thread builds, so the flags of the calling thread cover the whole build. On x86,
// LLVM's OpenMP runtime clears these flags when a parallel region ends, so with it only
// OppositeSignDistancesDoNotOcclude detects the invalid operation.
TEST(QgConstructionTest, InnerProductBuildRaisesNoInvalidOperation) {
    constexpr size_t kDim = 65;
    constexpr size_t kCount = 512;
    std::vector<float> data(kCount * kDim);
    uint32_t state = 42;
    for (size_t i = 0; i < kCount; ++i) {
        const float scale = i % 32 == 0 ? 8.0F * 0.16F : 0.16F;
        for (size_t j = 0; j < kDim; ++j) {
            state = 1664525U * state + 1013904223U;
            const int level = static_cast<int>(state >> 24) - 128;
            data[i * kDim + j] = static_cast<float>(level) * 0.0078125F * scale;
        }
    }
    for (const uint32_t bits : {32U, 4U}) {
        SCOPED_TRACE(bits);
        SymqgOptions options;
        options.metric = METRIC_IP;
        options.nbits = bits;
        options.seed = 42;
        SymqgIndex index(kDim, options);
        std::feclearexcept(FE_ALL_EXCEPT);
        index.add(data.data(), kCount, 1);
        EXPECT_EQ(std::fetestexcept(FE_INVALID), 0);
        EXPECT_EQ(index.num_points(), kCount);
    }
}

TEST(QgConstructionTest, BuildsCompleteRowsOverDuplicatePoints) {
    constexpr size_t kDim = 64;
    constexpr size_t kCount = 150;
    std::mt19937 rng(7);
    std::normal_distribution<float> normal;
    std::vector<float> data(kCount * kDim);
    // Every point of the second half repeats one of the first half.
    for (size_t i = 0; i < data.size() / 2; ++i) {
        data[i] = normal(rng);
        data[i + data.size() / 2] = data[i];
    }
    for (auto init : {QGInitialization::PiPNN, QGInitialization::Random}) {
        for (auto metric : {METRIC_L2, METRIC_COSINE}) {
            SCOPED_TRACE(::testing::Message() << static_cast<int>(init) << "/" << metric);
            QuantizedGraph<float> graph(
                kCount, kDim, 32, metric, RotatorType::FhtBlockRotator, 0, 42
            );
            QGBuilder builder(graph, 64, data.data(), 1, init, 42);
            builder.build();
            EXPECT_FALSE(builder.check_dup());
            const auto& rows = QGConstructionTestAccess::neighbors(builder);
            for (PID id = 0; id < kCount; ++id) {
                ASSERT_EQ(rows[id].size(), 32U);
                for (const auto& neighbor : rows[id]) {
                    EXPECT_NE(neighbor.id, id);
                    EXPECT_LT(neighbor.id, kCount);
                }
            }
        }
    }
}

TEST(BatchQueryTest, PreparedSumPreservesLookupTableAndMetric) {
    BatchQuery<float> reference, prepared;
    for (const size_t dimension : {64U, 1024U}) {
        std::vector<float> query(dimension), scratch(dimension * 4);
        for (size_t i = 0; i < dimension; ++i) {
            query[i] = std::sin(static_cast<float>(i) * 0.37F);
        }
        for (const MetricType metric : {METRIC_L2, METRIC_IP}) {
            reference.reset(query.data(), dimension, scratch.data(), metric);
            const float prepared_sum = reference.g_k1xsumq();
            prepared.set_g_add(17.0F);
            prepared.reset(query.data(), dimension, scratch.data(), metric, &prepared_sum);
            EXPECT_EQ(prepared.g_add(), 0.0F);
            EXPECT_EQ(prepared.g_k1xsumq(), reference.g_k1xsumq());
            EXPECT_EQ(prepared.delta(), reference.delta());
            EXPECT_EQ(prepared.sum_vl_lut(), reference.sum_vl_lut());
            EXPECT_TRUE(
                std::equal(reference.lut(), reference.lut() + dimension * 4, prepared.lut())
            );
            reference.set_g_add(1.5F);
            prepared.set_g_add(1.5F);
            EXPECT_EQ(prepared.g_add(), reference.g_add());
        }
    }
}

TEST(QgSearchTest, ScratchSearchMatchesRegularSearch) {
    for (const size_t dim : {64U, 65U, 1025U, 4097U}) {
        SCOPED_TRACE(dim);
        // Cover IDs beyond 255 at small dimensions; wide vectors need only
        // a non-complete graph with the same degree and search window.
        const size_t num_points = dim <= 65 ? 257 : 65;
        constexpr size_t kDegree = 32;
        constexpr size_t kEfSearch = 1;
        const size_t num_queries = dim == 64 ? 256 : 16;
        std::mt19937 rng(123);
        std::uniform_real_distribution<float> distribution(-1.0F, 1.0F);
        std::vector<float> data(num_points * dim);
        std::generate(data.begin(), data.end(), [&] { return distribution(rng); });

        for (const size_t bits : {0U, 4U, 8U}) {
            SCOPED_TRACE(bits);
            for (const MetricType metric : {METRIC_L2, METRIC_IP}) {
                SCOPED_TRACE(static_cast<int>(metric));
                QuantizedGraph<float> graph(
                    num_points, dim, kDegree, metric, RotatorType::FhtKacRotator, bits, 42
                );
                // Graph construction is setup here; cache vectors to avoid repeated
                // reconstruction. CachedResetMatchesFreshConstruction checks parity.
                QGBuilder builder(graph, kDegree, data.data(), 1, 42, true);

                std::vector<float> rotated_query(graph.padded_dim());
                std::vector<float> estimated_distances(kDegree);
                std::vector<float> lookup_table(graph.padded_dim() * 4);
                BatchQuery<float> batch_query;
                buffer::SearchBuffer<float> search_pool(kEfSearch);
                buffer::SearchBuffer<float> result_pool(1);
                VisitedSet visited(num_points, num_points / 10);

                PID label = kPidMax;
                float distance = 0.0F;
                EXPECT_THROW(
                    graph.search_with_scratch(
                        data.data(),
                        1,
                        &label,
                        &distance,
                        rotated_query.data(),
                        estimated_distances.data(),
                        lookup_table.data(),
                        batch_query,
                        search_pool,
                        result_pool,
                        visited
                    ),
                    std::logic_error
                );
                builder.build(2);

                for (size_t query_index = 0; query_index < num_queries; ++query_index) {
                    SCOPED_TRACE(query_index);
                    std::vector<float> query(dim);
                    std::generate(query.begin(), query.end(), [&] {
                        return distribution(rng);
                    });
                    PID regular_label = kPidMax;
                    float regular_distance = 0.0F;
                    graph.search_batch_with_ef(
                        query.data(), 1, 1, &regular_label, &regular_distance, kEfSearch
                    );

                    PID scratch_label = kPidMax;
                    float scratch_distance = 0.0F;
                    graph.search_with_scratch(
                        query.data(),
                        1,
                        &scratch_label,
                        &scratch_distance,
                        rotated_query.data(),
                        estimated_distances.data(),
                        lookup_table.data(),
                        batch_query,
                        search_pool,
                        result_pool,
                        visited
                    );

                    EXPECT_EQ(scratch_label, regular_label);
                    EXPECT_FLOAT_EQ(scratch_distance, regular_distance);
                    const float expected_distance =
                        metric == METRIC_IP
                            ? dot_product_dis(
                                  query.data(), data.data() + scratch_label * dim, dim
                              )
                            : euclidean_sqr(
                                  query.data(), data.data() + scratch_label * dim, dim
                              );
                    if (bits == 0) {
                        EXPECT_NEAR(scratch_distance, expected_distance, 1e-5F);
                    }
                }

                if (metric == METRIC_L2 && bits == 0) {
                    const PID hint = static_cast<PID>(num_points - 1);
                    PID hinted_label = kPidMax;
                    float hinted_distance = 1.0F;
                    graph.search_with_scratch(
                        data.data() + hint * dim,
                        1,
                        &hinted_label,
                        &hinted_distance,
                        rotated_query.data(),
                        estimated_distances.data(),
                        lookup_table.data(),
                        batch_query,
                        search_pool,
                        result_pool,
                        visited,
                        hint
                    );
                    EXPECT_EQ(hinted_label, hint);
                    EXPECT_FLOAT_EQ(hinted_distance, 0.0F);
                }
            }
        }
    }
}

TEST(QgSearchTest, SingleResultMatchesTopKWithTiesAndHints) {
    constexpr size_t kCount = 65;
    for (size_t dim : {64U, 65U}) {
        for (size_t bits : {0U, 4U, 8U}) {
            for (auto metric : {METRIC_L2, METRIC_IP}) {
                for (bool tied : {false, true}) {
                    SCOPED_TRACE(
                        ::testing::Message()
                        << dim << "/" << bits << "/" << metric << "/" << tied
                    );
                    std::vector<float> data(kCount * dim, 0.25F);
                    if (!tied) {
                        for (size_t i = 0; i < data.size(); ++i) {
                            data[i] = std::sin(static_cast<float>(i) * 0.13F);
                        }
                    }
                    QuantizedGraph<float> graph(
                        kCount, dim, 32, metric, RotatorType::FhtKacRotator, bits, 42
                    );
                    QGBuilder builder(graph, 64, data.data(), 1, 42, true);
                    builder.build();
                    std::vector<float> rotated(graph.padded_dim());
                    std::vector<float> estimates(graph.degree_bound());
                    std::vector<float> lut(graph.padded_dim() * 4);
                    BatchQuery<float> query;
                    buffer::SearchBuffer<float> search_pool(kCount);
                    buffer::SearchBuffer<float> one_result(1), two_results(2);
                    VisitedSet visited(kCount);
                    for (PID hint : {kPidMax, graph.entry_point(), PID{64}}) {
                        for (size_t i = 0; i < 4; ++i) {
                            PID single = kPidMax;
                            float distance = 0;
                            std::array<PID, 2> expected{};
                            std::array<float, 2> expected_distances{};
                            graph.search_with_scratch(
                                data.data() + i * dim,
                                2,
                                expected.data(),
                                expected_distances.data(),
                                rotated.data(),
                                estimates.data(),
                                lut.data(),
                                query,
                                search_pool,
                                two_results,
                                visited,
                                hint
                            );
                            graph.search_with_scratch(
                                data.data() + i * dim,
                                1,
                                &single,
                                &distance,
                                rotated.data(),
                                estimates.data(),
                                lut.data(),
                                query,
                                search_pool,
                                one_result,
                                visited,
                                hint
                            );
                            EXPECT_EQ(single, expected[0]);
                            EXPECT_EQ(distance, expected_distances[0]);
                        }
                    }
                }
            }
        }
    }
}

TEST(QgSearchTest, ScratchSearchRejectsDefaultVisitedSet) {
    constexpr size_t kCount = 66;
    constexpr size_t kDim = 64;
    constexpr size_t kDegree = 32;
    constexpr size_t kEfSearch = 32;
    std::mt19937 rng(123);
    std::uniform_real_distribution<float> distribution(-1.0F, 1.0F);
    std::vector<float> data(kCount * kDim);
    std::generate(data.begin(), data.end(), [&] { return distribution(rng); });

    QuantizedGraph<float> graph(kCount, kDim, kDegree);
    QGBuilder builder(graph, kDegree, data.data(), 1, 42);
    builder.build(2);

    std::vector<float> rotated_query(graph.padded_dim());
    std::vector<float> estimated_distances(kDegree);
    std::vector<float> lookup_table(graph.padded_dim() * 4);
    BatchQuery<float> batch_query;
    buffer::SearchBuffer<float> search_pool(kEfSearch);
    buffer::SearchBuffer<float> result_pool(1);
    VisitedSet visited;
    EXPECT_FALSE(visited.initialized());
    try {
        PID label = kPidMax;
        float distance = 0.0F;
        graph.search_with_scratch(
            data.data(),
            1,
            &label,
            &distance,
            rotated_query.data(),
            estimated_distances.data(),
            lookup_table.data(),
            batch_query,
            search_pool,
            result_pool,
            visited
        );
        FAIL() << "Expected an uninitialized visited set to be rejected";
    } catch (const std::invalid_argument& error) {
        EXPECT_STREQ(error.what(), "QuantizedGraph visited set must be initialized");
    }
    visited.initialize(kCount, kCount / 10);

    for (size_t query_index = 0; query_index < 2; ++query_index) {
        const float* query = data.data() + query_index * kDim;
        PID regular_label = kPidMax;
        PID scratch_label = kPidMax;
        float regular_distance = 0.0F;
        float scratch_distance = 0.0F;
        graph.search_batch_with_ef(
            query, 1, 1, &regular_label, &regular_distance, kEfSearch
        );
        graph.search_with_scratch(
            query,
            1,
            &scratch_label,
            &scratch_distance,
            rotated_query.data(),
            estimated_distances.data(),
            lookup_table.data(),
            batch_query,
            search_pool,
            result_pool,
            visited
        );
        EXPECT_TRUE(visited.initialized());
        EXPECT_EQ(scratch_label, regular_label);
        EXPECT_FLOAT_EQ(scratch_distance, regular_distance);
    }
}

TEST(QgSearchTest, LookupTableResetMatchesFreshAcrossSizesAndModes) {
    Lut<float> reused;
    for (const size_t dim : {64U, 4160U, 128U, 64U}) {
        SCOPED_TRACE(dim);
        std::vector<float> query(dim), scratch(dim * 4);
        std::vector<uint16_t> hacc_scratch(dim * 4);
        for (const bool hacc : {false, true, false}) {
            SCOPED_TRACE(hacc);
            for (const bool zero : {false, true}) {
                for (size_t i = 0; i < dim; ++i) {
                    query[i] = zero ? 0.0F : static_cast<float>(i % 23) - 11.0F;
                }
                const Lut<float> fresh(query.data(), dim, hacc);
                reused.reset(query.data(), dim, scratch.data(), hacc_scratch.data(), hacc);
                EXPECT_FLOAT_EQ(reused.delta(), fresh.delta());
                EXPECT_FLOAT_EQ(reused.sum_vl(), fresh.sum_vl());
                const size_t bytes = dim * 4 * (hacc ? 2 : 1);
                EXPECT_TRUE(std::equal(fresh.lut(), fresh.lut() + bytes, reused.lut()));
                EXPECT_TRUE(std::isfinite(reused.delta()));
                EXPECT_TRUE(std::isfinite(reused.sum_vl()));
            }
        }
    }
}

TEST(QgConstructionTest, CopiedCacheOwnsItsQueryStorage) {
    constexpr size_t kCount = 65, kDim = 65;
    for (size_t bits : {4U, 8U}) {
        std::vector<float> data(kCount * kDim);
        for (size_t i = 0; i < data.size(); ++i) {
            data[i] = std::sin(static_cast<float>(i));
        }
        QuantizedGraph<float> graph(
            kCount, kDim, 32, METRIC_L2, RotatorType::FhtKacRotator, bits, 42
        );
        auto original = std::make_unique<QGBuilder>(graph, 64, data.data(), 1, 42, true);
        QGBuilder copy(*original);
        original.reset();
        std::fill(data.begin(), data.end(), std::numeric_limits<float>::quiet_NaN());
        std::vector<float>().swap(data);
        copy.build();
        for (const auto& row : QGConstructionTestAccess::neighbors(copy)) {
            ASSERT_EQ(row.size(), 32U);
            for (const auto& neighbor : row) {
                EXPECT_TRUE(std::isfinite(neighbor.distance));
            }
        }
    }
}

TEST(QgConstructionTest, CachedResetMatchesFreshConstruction) {
    // Keep more candidates than the degree bound so construction still prunes,
    // without making every reset repeat a large graph build.
    constexpr size_t kCount = 41;
    constexpr size_t kEfBuild = 40;
    for (auto init : {QGInitialization::Random, QGInitialization::PiPNN}) {
        for (size_t dim : {65U, 1025U}) {
            for (auto metric : {METRIC_L2, METRIC_IP}) {
                for (size_t bits : {0U, 4U, 8U}) {
                    SCOPED_TRACE(
                        ::testing::Message() << dim << "/" << metric << "/" << bits
                    );
                    std::mt19937 rng(123);
                    std::normal_distribution<float> normal;
                    std::vector<float> data(kCount * dim);
                    std::generate(data.begin(), data.end(), [&] { return normal(rng); });
                    QuantizedGraph<float> cached(
                        kCount, dim, 32, metric, RotatorType::FhtKacRotator, bits, 42
                    );
                    QGBuilder builder(cached, kEfBuild, data.data(), 1, init, 42, true);
                    for (size_t iteration = 0; iteration < 3; ++iteration) {
                        SCOPED_TRACE(iteration);
                        if (iteration > 0) {
                            for (float& value : data) {
                                value += 0.2F * normal(rng);
                            }
                            builder.reset(data.data());
                        }
                        QuantizedGraph<float> fresh(
                            kCount, dim, 32, metric, RotatorType::FhtKacRotator, bits, 42
                        );
                        QGBuilder fresh_builder(fresh, kEfBuild, data.data(), 1, init, 42);
                        builder.build();
                        fresh_builder.build();
                        EXPECT_EQ(cached.entry_point(), fresh.entry_point());
                        EXPECT_EQ(
                            QGConstructionTestAccess::rows(cached),
                            QGConstructionTestAccess::rows(fresh)
                        );
                    }
                }
            }
        }
    }
}

TEST(QgConstructionTest, RefreshMovesVerticesAndKeepsEdges) {
    constexpr size_t kCount = 41;
    constexpr size_t kEfBuild = 40;
    // Rows after the move without the build cache, which the cached runs must match.
    std::map<std::tuple<size_t, int, size_t>, std::vector<char>> moved_rows;
    for (bool cache : {false, true}) {
        for (size_t dim : {65U, 1025U}) {
            for (auto metric : {METRIC_L2, METRIC_IP, METRIC_COSINE}) {
                for (size_t threads : {1U, 3U}) {
                    SCOPED_TRACE(
                        ::testing::Message() << cache << "/" << dim << "/"
                                             << static_cast<int>(metric) << "/" << threads
                    );
                    std::mt19937 rng(123);
                    std::normal_distribution<float> normal;
                    std::vector<float> original(kCount * dim);
                    std::generate(original.begin(), original.end(), [&] {
                        return normal(rng);
                    });
                    // Each vertex takes the next one's position, plus noise, so the
                    // vertex nearest the mean, the entry point, changes.
                    std::vector<float> moved(original.size());
                    for (size_t id = 0; id < kCount; ++id) {
                        const size_t source = (id + 1) % kCount;
                        for (size_t j = 0; j < dim; ++j) {
                            moved[id * dim + j] =
                                original[source * dim + j] + 0.2F * normal(rng);
                        }
                    }
                    QuantizedGraph<float> graph(
                        kCount, dim, 32, metric, RotatorType::FhtKacRotator, 0, 42
                    );
                    QGBuilder builder(
                        graph,
                        kEfBuild,
                        original.data(),
                        threads,
                        QGInitialization::PiPNN,
                        42,
                        cache
                    );
                    builder.build();
                    const auto built_rows = QGConstructionTestAccess::rows(graph);
                    const auto edges = QGConstructionTestAccess::neighbor_ids(graph);

                    // Re-encoding the built vectors reproduces the built rows.
                    builder.refresh(original.data());
                    EXPECT_EQ(QGConstructionTestAccess::rows(graph), built_rows);

                    const PID built_entry = graph.entry_point();
                    builder.refresh(moved.data());
                    EXPECT_EQ(QGConstructionTestAccess::neighbor_ids(graph), edges);
                    // The entry point is the one a build over the moved vectors picks.
                    QuantizedGraph<float> fresh(
                        kCount, dim, 32, metric, RotatorType::FhtKacRotator, 0, 42
                    );
                    QGBuilder fresh_builder(
                        fresh, kEfBuild, moved.data(), 1, QGInitialization::PiPNN, 42
                    );
                    fresh_builder.build();
                    EXPECT_NE(graph.entry_point(), built_entry);
                    EXPECT_EQ(graph.entry_point(), fresh.entry_point());
                    // A cosine graph stores and encodes the normalized vectors.
                    const auto stored_moved = metric == METRIC_COSINE
                                                  ? rabitq_test::normalized_rows(moved, dim)
                                                  : moved;
                    const auto stored = QGConstructionTestAccess::codes(graph);
                    ASSERT_EQ(stored.size(), stored_moved.size() * sizeof(float));
                    EXPECT_EQ(
                        std::memcmp(stored.data(), stored_moved.data(), stored.size()), 0
                    );
                    EXPECT_NE(QGConstructionTestAccess::rows(graph), built_rows);
                    EXPECT_EQ(
                        QGConstructionTestAccess::rows(graph),
                        QGConstructionTestAccess::rows_encoded_at(
                            graph, stored_moved, metric
                        )
                    );
                    EXPECT_EQ(graph.num_points(), kCount);
                    const auto key =
                        std::make_tuple(dim, static_cast<int>(metric), threads);
                    if (cache) {
                        EXPECT_EQ(
                            QGConstructionTestAccess::rows(graph), moved_rows.at(key)
                        );
                    } else {
                        moved_rows[key] = QGConstructionTestAccess::rows(graph);
                    }

                    builder.refresh(original.data());
                    EXPECT_EQ(QGConstructionTestAccess::rows(graph), built_rows);
                    EXPECT_EQ(graph.entry_point(), built_entry);
                }
            }
        }
    }
}

TEST(QgConstructionTest, RefineAfterRefreshScoresTheMovedVertices) {
    constexpr size_t kCount = 41;
    constexpr size_t kDim = 65;
    for (bool cache : {false, true}) {
        SCOPED_TRACE(cache);
        std::mt19937 rng(7);
        std::normal_distribution<float> normal;
        std::vector<float> original(kCount * kDim);
        std::generate(original.begin(), original.end(), [&] { return normal(rng); });
        std::vector<float> moved(original.size());
        for (size_t id = 0; id < kCount; ++id) {
            for (size_t j = 0; j < kDim; ++j) {
                moved[id * kDim + j] = original[((id + 1) % kCount) * kDim + j];
            }
        }
        QuantizedGraph<float> graph(
            kCount, kDim, 32, METRIC_L2, RotatorType::FhtKacRotator, 0, 42
        );
        QGBuilder builder(
            graph, 40, original.data(), 1, QGInitialization::PiPNN, 42, cache
        );
        builder.build();
        builder.refresh(moved.data());
        EXPECT_EQ(QGConstructionTestAccess::stale_scores(builder), 0U);
        builder.refine();
        EXPECT_EQ(QGConstructionTestAccess::stale_scores(builder), 0U);
    }
}

TEST(QgConstructionTest, RefreshRejectsUnbuiltQuantizedAndInvalidInput) {
    constexpr size_t kCount = 41;
    constexpr size_t kDim = 65;
    std::mt19937 rng(7);
    std::normal_distribution<float> normal;
    std::vector<float> data(kCount * kDim);
    std::generate(data.begin(), data.end(), [&] { return normal(rng); });

    QuantizedGraph<float> graph(
        kCount, kDim, 32, METRIC_L2, RotatorType::FhtKacRotator, 0, 42
    );
    QGBuilder builder(graph, 40, data.data(), 1, QGInitialization::PiPNN, 42);
    try {
        builder.refresh(data.data());
        ADD_FAILURE() << "expected std::logic_error";
    } catch (const std::logic_error& error) {
        EXPECT_STREQ(error.what(), "QuantizedGraph refresh requires a built graph");
    }
    builder.build();
    const auto built_rows = QGConstructionTestAccess::rows(graph);

    EXPECT_THROW(builder.refresh(nullptr), std::invalid_argument);
    std::vector<float> invalid = data;
    invalid[3] = std::numeric_limits<float>::quiet_NaN();
    EXPECT_THROW(builder.refresh(invalid.data()), std::invalid_argument);
    // Rejected input leaves the built graph unchanged and searchable.
    EXPECT_EQ(QGConstructionTestAccess::rows(graph), built_rows);
    EXPECT_EQ(graph.num_points(), kCount);

    QuantizedGraph<float> quantized(
        kCount, kDim, 32, METRIC_L2, RotatorType::FhtKacRotator, 4, 42
    );
    QGBuilder quantized_builder(quantized, 40, data.data(), 1, QGInitialization::PiPNN, 42);
    quantized_builder.build();
    try {
        quantized_builder.refresh(data.data());
        ADD_FAILURE() << "expected std::logic_error";
    } catch (const std::logic_error& error) {
        EXPECT_STREQ(error.what(), "QuantizedGraph refresh requires a raw-vector graph");
    }
}

TEST(QgConstructionTest, ParallelBuildMatchesSerialWithDistanceTies) {
    // Integer lattice points and repeated points have many equal distances, so no
    // candidate list may depend on which thread collected a candidate first.
    constexpr size_t kDim = 64;
    std::mt19937 rng(3);
    std::uniform_int_distribution<int> coordinate(-2, 2);
    std::vector<float> lattice(2048 * kDim);
    std::generate(lattice.begin(), lattice.end(), [&] {
        return static_cast<float>(coordinate(rng));
    });
    std::normal_distribution<float> normal;
    std::vector<float> repeated(2048 * kDim);
    for (size_t id = 0; id < 2048; id += 2) {
        std::generate_n(repeated.begin() + id * kDim, kDim, [&] { return normal(rng); });
        std::copy_n(repeated.begin() + id * kDim, kDim, repeated.begin() + (id + 1) * kDim);
    }
    for (const auto* data : {&lattice, &repeated}) {
        for (auto metric : {METRIC_L2, METRIC_IP}) {
            for (size_t bits : {0U, 4U}) {
                SCOPED_TRACE(
                    ::testing::Message() << (data == &lattice ? "lattice" : "repeated")
                                         << "/" << static_cast<int>(metric) << "/" << bits
                );
                const auto build = [&](size_t threads) {
                    QuantizedGraph<float> graph(
                        2048, kDim, 32, metric, RotatorType::FhtBlockRotator, bits, 42
                    );
                    QGBuilder builder(
                        graph, 40, data->data(), threads, QGInitialization::PiPNN, 42
                    );
                    builder.build();
                    return QGConstructionTestAccess::rows(graph);
                };
                const auto serial = build(1);
                for (size_t threads : {4U, 16U}) {
                    EXPECT_EQ(build(threads), serial) << threads;
                }
            }
        }
    }
}

TEST(QgConstructionTest, FullReversePoolKeepsTheNearestCandidates) {
    // Every vertex lists vertex 0, and distances to it shrink as IDs grow, so its
    // reverse pool overflows and must keep the highest IDs, whatever order threads
    // deliver candidates in.
    constexpr size_t kCount = 1601;
    constexpr size_t kDim = 64;
    std::vector<float> data(kCount * kDim, 0.0F);
    for (size_t id = 1; id < kCount; ++id) {
        data[id * kDim] = static_cast<float>(kCount - id);
    }
    for (size_t threads : {1U, 4U}) {
        SCOPED_TRACE(threads);
        QuantizedGraph<float> graph(
            kCount, kDim, 32, METRIC_L2, RotatorType::FhtKacRotator, 0, 42
        );
        QGBuilder builder(graph, 64, data.data(), threads, QGInitialization::Random, 42);
        QGConstructionTestAccess::prepare_reverse_fan_in(builder);
        QGConstructionTestAccess::reverse_prune(builder, false);
        std::vector<PID> kept;
        for (const auto& candidate : QGConstructionTestAccess::reverse_pool(builder, 0)) {
            kept.push_back(candidate.id);
        }
        std::sort(kept.begin(), kept.end());
        // 750 pool entries plus 32 slots for the empty row.
        ASSERT_EQ(kept.size(), 782U);
        EXPECT_EQ(kept.front(), kCount - kept.size());
        EXPECT_EQ(kept.back(), kCount - 1);
        EXPECT_EQ(std::adjacent_find(kept.begin(), kept.end()), kept.end());
    }
}

TEST(QgCompatibilityTest, SupportsExplicitAndDeducedFloatTypes) {
    using Graph = rabitqlib::symqg::QuantizedGraph<float>;
    static_assert(std::is_same_v<Graph, rabitqlib::symqg::QuantizedGraph<>>);
    static_assert(!std::is_copy_constructible_v<Graph>);
    static_assert(std::is_nothrow_move_constructible_v<Graph>);
    static_assert(std::is_nothrow_move_assignable_v<Graph>);

    Graph explicit_graph;
    rabitqlib::symqg::QuantizedGraph deduced_graph;
    rabitqlib::symqg::QuantizedGraph configured_graph(64, 64, 32);
    static_assert(std::is_same_v<decltype(deduced_graph), Graph>);
    static_assert(std::is_same_v<decltype(configured_graph), Graph>);
    EXPECT_EQ(explicit_graph.num_vertices(), 0);
    EXPECT_EQ(deduced_graph.num_vertices(), 0);
    EXPECT_EQ(configured_graph.num_vertices(), 64);
    Graph moved_graph(std::move(configured_graph));
    explicit_graph = std::move(moved_graph);
    EXPECT_EQ(explicit_graph.dimension(), 64);
}

TEST(QgLayoutTest, KeepsVectorsCodesAndNeighborsInContiguousRows) {
    for (size_t bits : {0U, 4U, 8U}) {
        SCOPED_TRACE(bits);
        QuantizedGraph<float> graph(
            33, 65, 32, METRIC_L2, RotatorType::FhtKacRotator, bits
        );
        QGConstructionTestAccess::check_contiguous_rows(graph);
    }
}

static_assert(std::is_copy_constructible_v<Lut<float>>);
static_assert(std::is_move_constructible_v<Lut<float>>);

static_assert(
    !std::is_constructible_v<
        QGBuilder,
        QuantizedGraph<float>&,
        uint32_t,
        const float*,
        const std::vector<size_t>&,
        const std::vector<PID>&,
        size_t>,
    "Intermediate graph input must not be part of the public builder API"
);

TEST(QgEstimatorTest, MatchesExactDistancesForCollinearResiduals) {
    for (size_t dim : {64U, 1024U, 1088U}) {
        for (auto metric : {METRIC_L2, METRIC_IP}) {
            SCOPED_TRACE(::testing::Message() << dim << "/" << metric);
            std::vector<float> centroid(dim, 0.125F), query(dim, 0.0625F);
            std::vector<float> data(fastscan::kBatchSize * dim);
            for (size_t i = 0; i < fastscan::kBatchSize; ++i) {
                // Collinear residuals have exact codes, including the zero-residual case.
                const float value = 0.125F + (static_cast<float>(i % 3) - 1.0F) * 0.03125F;
                std::fill_n(data.data() + i * dim, dim, value);
            }
            std::vector<char> batch(QGBatchDataMap<float>::data_bytes(dim));
            quant::quantize_qg_batch(
                data.data(),
                centroid.data(),
                fastscan::kBatchSize,
                dim,
                batch.data(),
                metric
            );
            const auto distance =
                metric == METRIC_IP ? dot_product_dis<float> : euclidean_sqr<float>;
            const float vertex_distance = distance(query.data(), centroid.data(), dim);
            BatchQuery<float> q_obj(query.data(), dim, metric);
            q_obj.set_g_add(vertex_distance);
            std::array<float, fastscan::kBatchSize> estimates{};
            std::vector<decltype(&simd::qg_batch_estdist)> backends{
                simd::qg_batch_estdist_generic, simd::qg_batch_estdist};
#if defined(__x86_64__) || defined(_M_X64)
            if (cpu::has_avx2()) {
                backends.push_back(simd::qg_batch_estdist_avx2);
            }
#endif
#if defined(__x86_64__) || defined(_M_X64)
            if (cpu::has_avx512_core()) {
                backends.push_back(simd::qg_batch_estdist_avx512);
            }
#endif
            for (auto backend : backends) {
                backend(batch.data(), q_obj, dim, estimates.data());
                for (size_t i = 0; i < fastscan::kBatchSize; ++i) {
                    EXPECT_NEAR(
                        estimates[i],
                        distance(query.data(), data.data() + i * dim, dim),
                        1e-5F
                    );
                }
            }
            qg_batch_estdist(batch.data(), q_obj, dim, estimates.data());
            EXPECT_FLOAT_EQ(
                q_obj.g_add(), metric == METRIC_IP ? vertex_distance - 1 : vertex_distance
            );
            for (size_t i = 0; i < fastscan::kBatchSize; ++i) {
                EXPECT_NEAR(
                    estimates[i], distance(query.data(), data.data() + i * dim, dim), 1e-5F
                );
            }
        }
    }
}

TEST(QgEstimatorTest, CandidateMaskBackendsMatchScalarOrdering) {
    std::array<float, fastscan::kBatchSize> distances{};
    for (size_t lane = 0; lane < distances.size(); ++lane) {
        distances[lane] = static_cast<float>(lane % 7) - 2.0F;
    }
    distances[3] = std::numeric_limits<float>::quiet_NaN();
    distances[17] = std::numeric_limits<float>::infinity();
    distances[29] = -std::numeric_limits<float>::infinity();

    constexpr float kThreshold = 2.0F;
    // Keep residues 0..4 in each group of seven, except +inf at lane 17.
    // Unordered NaN at lane 3 and -inf at lane 29 remain candidates.
    constexpr uint32_t kExpected = 0xF3E5CF9FU;
    EXPECT_EQ(simd::qg_candidate_mask_generic(distances.data(), kThreshold), kExpected);
#if defined(__x86_64__) || defined(_M_X64)
    if (cpu::has_avx2()) {
        EXPECT_EQ(simd::qg_candidate_mask_avx2(distances.data(), kThreshold), kExpected);
    }
#endif
}

TEST(QgConstructionTest, BuildsAndPrunesAfterInputReleaseUsingExistingCodes) {
    constexpr size_t kCount = 65, kDim = 65;
    for (auto metric : {METRIC_L2, METRIC_IP}) {
        for (size_t bits : {4U, 8U}) {
            for (bool constant : {false, true}) {
                SCOPED_TRACE(
                    ::testing::Message() << metric << "/" << bits << "/" << constant
                );
                std::vector<float> data(kCount * kDim, 2.0F);
                if (!constant) {
                    for (size_t i = 0; i < data.size(); ++i) {
                        data[i] += std::sin(static_cast<float>(i) * 0.13F) *
                                   static_cast<float>(1 + (i / kDim) % 4);
                    }
                }
                QuantizedGraph<float> graph(
                    kCount, kDim, 32, metric, RotatorType::FhtKacRotator, bits
                );
                QGBuilder builder(graph, 64, data.data(), 1);
                const auto codes = QGConstructionTestAccess::codes(graph);
                std::fill(
                    data.begin(), data.end(), std::numeric_limits<float>::quiet_NaN()
                );
                std::vector<float>().swap(data);
                builder.build();
                EXPECT_EQ(QGConstructionTestAccess::codes(graph), codes);
                EXPECT_FALSE(builder.check_dup());
                EXPECT_FLOAT_EQ(builder.avg_degree(), 32);
                const auto& neighbors = QGConstructionTestAccess::neighbors(builder);
                for (PID id = 0; id < kCount; ++id) {
                    ASSERT_EQ(neighbors[id].size(), 32U);
                    for (const auto& neighbor : neighbors[id]) {
                        EXPECT_NE(neighbor.id, id);
                        ASSERT_LT(neighbor.id, kCount);
                        const auto expected =
                            QGConstructionTestAccess::estimate(graph, id, neighbor.id);
                        EXPECT_NEAR(neighbor.distance, expected[0], expected[1]);
                    }
                }
            }
        }
    }
}

TEST(QgConstructionTest, EncodedSeedSearchMatchesRetainedScores) {
    constexpr size_t kCount = 97, kDim = 65, kDegree = 32;
    std::vector<float> data(kCount * kDim);
    for (size_t i = 0; i < data.size(); ++i) {
        data[i] = std::sin(static_cast<float>(i) * 0.13F);
    }
    std::vector<size_t> offsets{0};
    std::vector<PID> edges;
    for (PID i = 0; i < kCount; ++i) {
        for (size_t j = 0; j < i % (kDegree + 1); ++j) {
            edges.push_back((i + j + 1) % kCount);
        }
        offsets.push_back(edges.size());
    }
    for (auto metric : {METRIC_L2, METRIC_IP}) {
        for (size_t bits : {0U, 4U, 8U}) {
            SCOPED_TRACE(::testing::Message() << metric << "/" << bits);
            QuantizedGraph<float> graph(
                kCount, kDim, kDegree, metric, RotatorType::FhtKacRotator, bits
            );
            // Both builders search the same immutable encoded graph/rotation.
            auto compact = QGConstructionTestAccess::from_graph(
                graph, 8, data.data(), offsets, edges, 2
            );
            auto retained = QGConstructionTestAccess::from_graph(
                graph, 8, data.data(), offsets, edges, 2
            );
            QGConstructionTestAccess::retain_seed_scores(retained);
            QGConstructionTestAccess::search(compact);
            QGConstructionTestAccess::search(retained);
            for (PID i = 0; i < kCount; ++i) {
                const auto& actual = QGConstructionTestAccess::neighbors(compact)[i];
                const auto& expected = QGConstructionTestAccess::neighbors(retained)[i];
                ASSERT_EQ(actual.size(), expected.size());
                for (size_t j = 0; j < actual.size(); ++j) {
                    EXPECT_EQ(actual[j].id, expected[j].id);
                    EXPECT_FLOAT_EQ(actual[j].distance, expected[j].distance);
                }
            }
        }
    }
}

TEST(QgConstructionTest, RejectsAValueThatIsNoRotatorType) {
    try {
        QuantizedGraph<float> graph(
            64, 64, 32, METRIC_L2, static_cast<RotatorType>(3), 0, 1
        );
        FAIL() << "an unknown rotator type must be rejected";
    } catch (const std::invalid_argument& error) {
        EXPECT_STREQ(error.what(), "QuantizedGraph rotator type is invalid");
    }
}

TEST(QgConstructionTest, DefaultsToPipnnInitialization) {
    constexpr size_t kCount = 97, kDim = 65, kDegree = 32;
    std::vector<float> data(kCount * kDim);
    for (size_t i = 0; i < data.size(); ++i) {
        data[i] = std::sin(static_cast<float>(i) * 0.13F);
    }
    for (auto metric : {METRIC_L2, METRIC_IP}) {
        const auto seed =
            detail::build_initial_graph(data.data(), kCount, kDim, kDegree, metric, 1);
        for (size_t bits : {0U, 4U, 8U}) {
            SCOPED_TRACE(::testing::Message() << metric << "/" << bits);
            QuantizedGraph<float> graph(
                kCount, kDim, kDegree, metric, RotatorType::FhtKacRotator, bits
            );
            QGBuilder builder(graph, 64, data.data(), 1);
            for (PID i = 0; i < kCount; ++i) {
                std::vector<PID> expected(
                    seed.neighbors.begin() + static_cast<ptrdiff_t>(seed.offsets[i]),
                    seed.neighbors.begin() + static_cast<ptrdiff_t>(seed.offsets[i + 1])
                );
                std::sort(expected.begin(), expected.end());
                ASSERT_EQ(QGConstructionTestAccess::degrees(builder)[i], expected.size());
                EXPECT_TRUE(QGConstructionTestAccess::neighbors(builder)[i].empty());
                const auto actual = QGConstructionTestAccess::encoded_neighbors(graph, i);
                for (size_t j = 0; j < expected.size(); ++j) {
                    EXPECT_EQ(actual[j], expected[j]);
                }
            }
            builder.build();
            EXPECT_FLOAT_EQ(builder.avg_degree(), kDegree);
            EXPECT_FALSE(builder.check_dup());
        }
    }
}

TEST(QgConstructionTest, AverageDegreeDoesNotWrapAboveUint32Range) {
    std::vector<float> data(65 * 65, 0.5F);
    QuantizedGraph<float> graph(65, 65, 32);
    QGBuilder builder(graph, 64, data.data(), 1, QGInitialization::Random);
    // 65 degrees of 2^31 sum past 2^32; a 32-bit accumulator would wrap.
    QGConstructionTestAccess::set_degrees(builder, uint32_t{1} << 31U);
    EXPECT_FLOAT_EQ(builder.avg_degree(), 2147483648.0F);
}

TEST(QgConstructionTest, SupportsExplicitRandomInitialization) {
    std::vector<float> data(65 * 65, 0.5F);
    QuantizedGraph<float> graph(65, 65, 32);
    QGBuilder builder(graph, 64, data.data(), 1, QGInitialization::Random);
    for (const auto& row : QGConstructionTestAccess::neighbors(builder)) {
        EXPECT_EQ(row.size(), 32U);
    }
    builder.build();
    EXPECT_FLOAT_EQ(builder.avg_degree(), 32);
    EXPECT_FALSE(builder.check_dup());
    std::array<PID, 4> before{}, after{};
    std::array<float, 4> before_distances{}, after_distances{};
    graph.search_batch_with_ef(
        data.data(), 1, 4, before.data(), before_distances.data(), 64
    );
    EXPECT_THROW(builder.build(0), std::invalid_argument);
    EXPECT_THROW(builder.build(1), std::invalid_argument);
    // Rejected pass counts must not invalidate an already searchable graph.
    graph.search_batch_with_ef(data.data(), 1, 4, after.data(), after_distances.data(), 64);
    EXPECT_EQ(before, after);
    EXPECT_EQ(before_distances, after_distances);
    EXPECT_THROW(
        (QGBuilder(graph, 64, data.data(), 1, static_cast<QGInitialization>(255))),
        std::invalid_argument
    );
}

TEST(QgConstructionTest, RejectsNullDataForEveryInitializationMode) {
    QuantizedGraph<float> graph(33, 64, 32);
    EXPECT_THROW(
        (QGBuilder(graph, 32, nullptr, 1, QGInitialization::PiPNN)), std::invalid_argument
    );
    EXPECT_THROW(
        (QGBuilder(graph, 32, nullptr, 1, QGInitialization::Random)), std::invalid_argument
    );
}

TEST(QgConstructionTest, UsesExplicitThreadCountsWithoutChangingCallerState) {
    constexpr size_t kCount = 33, kDim = 64;
    std::vector<float> data(kCount * kDim, 0.25F);
    const int caller_threads = omp_get_max_threads();

    QuantizedGraph<float> first(kCount, kDim, 32);
    QuantizedGraph<float> second(kCount, kDim, 32);
    QGBuilder first_builder(first, 32, data.data(), 1, QGInitialization::Random);
    EXPECT_EQ(omp_get_max_threads(), caller_threads);
    QGBuilder second_builder(second, 32, data.data(), 2, QGInitialization::PiPNN);
    EXPECT_EQ(omp_get_max_threads(), caller_threads);

    first_builder.build(2);
    second_builder.build(2);
    EXPECT_EQ(omp_get_max_threads(), caller_threads);
}

TEST(QgConstructionTest, InitializesUnusedPartialBatchFactors) {
    constexpr size_t kCount = 33, kDim = 64;
    std::vector<float> data(kCount * kDim);
    for (size_t i = 0; i < data.size(); ++i) {
        data[i] = std::sin(static_cast<float>(i) * 0.17F);
    }
    QuantizedGraph<float> graph(kCount, kDim, 32);
    QGConstructionTestAccess::copy_vectors(graph, data.data(), 1);
    QGConstructionTestAccess::fill_batch_factors(
        graph, 0, std::numeric_limits<float>::quiet_NaN()
    );
    QGConstructionTestAccess::update(graph, 0, {1});

    const auto active = QGConstructionTestAccess::batch_factors(graph, 0, 0);
    EXPECT_TRUE(std::isfinite(active.first));
    EXPECT_TRUE(std::isfinite(active.second));
    for (size_t lane = 1; lane < fastscan::kBatchSize; ++lane) {
        const auto factors = QGConstructionTestAccess::batch_factors(graph, 0, lane);
        EXPECT_FLOAT_EQ(factors.first, 0.0F);
        EXPECT_FLOAT_EQ(factors.second, 0.0F);
    }
}

TEST(QgConstructionTest, FullyInitializesRowsBeforeSearchAndSave) {
    constexpr size_t kCount = 65, kDim = 65;
    std::vector<float> data(kCount * kDim);
    for (size_t i = 0; i < data.size(); ++i) {
        data[i] = std::sin(static_cast<float>(i) * 0.13F);
    }
    for (auto metric : {METRIC_L2, METRIC_IP}) {
        for (size_t bits : {0U, 4U, 8U}) {
            for (auto init : {QGInitialization::PiPNN, QGInitialization::Random}) {
                SCOPED_TRACE(
                    ::testing::Message()
                    << metric << "/" << bits << "/" << static_cast<int>(init)
                );
                QuantizedGraph<float> zeroed(
                    kCount, kDim, 32, metric, RotatorType::FhtKacRotator, bits, 42
                );
                QuantizedGraph<float> poisoned(
                    kCount, kDim, 32, metric, RotatorType::FhtKacRotator, bits, 42
                );
                QGConstructionTestAccess::fill_storage(zeroed, 0.0F);
                QGConstructionTestAccess::fill_storage(
                    poisoned, std::numeric_limits<float>::quiet_NaN()
                );
                QGBuilder zeroed_builder(zeroed, 48, data.data(), 1, init, 42);
                QGBuilder poisoned_builder(poisoned, 48, data.data(), 1, init, 42);
                zeroed_builder.build();
                poisoned_builder.build();
                EXPECT_EQ(
                    QGConstructionTestAccess::rows(zeroed),
                    QGConstructionTestAccess::rows(poisoned)
                );
            }
        }
    }
}

TEST(QgConstructionTest, RefinesPartialSeedOnceAfterReleasingInputs) {
    constexpr size_t kCount = 97, kDim = 65, kDegree = 64;
    constexpr std::array<size_t, 6> kDegrees{0, 1, 31, 32, 33, 64};
    for (auto metric : {METRIC_L2, METRIC_IP}) {
        for (size_t bits : {0U, 4U, 8U}) {
            SCOPED_TRACE(::testing::Message() << metric << "/" << bits);
            std::vector<float> data(kCount * kDim);
            for (size_t i = 0; i < data.size(); ++i) {
                data[i] = std::sin(static_cast<float>(i) * 0.13F);
            }
            const std::vector<float> query(data.begin(), data.begin() + kDim);
            std::vector<size_t> offsets{0};
            std::vector<PID> edges;
            for (size_t i = 0; i < kCount; ++i) {
                for (size_t j = 0; j < kDegrees[i % kDegrees.size()]; ++j) {
                    // Repeated IDs exercise import deduplication, including full rows.
                    edges.push_back((i + 1 + (i < kDegrees.size() ? j : j / 2)) % kCount);
                }
                offsets.push_back(edges.size());
            }
            QuantizedGraph<float> graph(
                kCount, kDim, kDegree, metric, RotatorType::FhtKacRotator, bits
            );
            QGConstructionTestAccess::fill_storage(
                graph, std::numeric_limits<float>::quiet_NaN()
            );
            auto builder = QGConstructionTestAccess::from_graph(
                graph, 96, data.data(), offsets, edges, 2
            );
            const auto stored_vectors = QGConstructionTestAccess::codes(graph);
            for (PID i = 0; i < kCount; ++i) {
                std::vector<PID> expected(
                    edges.begin() + static_cast<ptrdiff_t>(offsets[i]),
                    edges.begin() + static_cast<ptrdiff_t>(offsets[i + 1])
                );
                std::sort(expected.begin(), expected.end());
                expected.erase(
                    std::unique(expected.begin(), expected.end()), expected.end()
                );
                ASSERT_EQ(QGConstructionTestAccess::degrees(builder)[i], expected.size());
                const auto& row = QGConstructionTestAccess::neighbors(builder)[i];
                EXPECT_EQ(row.capacity(), 0U);
                for (size_t j = 0; j < expected.size(); ++j) {
                    EXPECT_EQ(
                        QGConstructionTestAccess::encoded_neighbors(graph, i)[j],
                        expected[j]
                    );
                }
            }
            std::vector<float>().swap(data);
            std::vector<size_t>().swap(offsets);
            std::vector<PID>().swap(edges);
            builder.refine();
            EXPECT_EQ(stored_vectors, QGConstructionTestAccess::codes(graph));
            EXPECT_FALSE(builder.check_dup());
            for (PID i = 0; i < kCount; ++i) {
                const auto& row = QGConstructionTestAccess::neighbors(builder)[i];
                ASSERT_EQ(row.size(), kDegree);
                EXPECT_EQ(QGConstructionTestAccess::degrees(builder)[i], kDegree);
                for (size_t j = 0; j < row.size(); ++j) {
                    EXPECT_LT(row[j].id, kCount);
                    EXPECT_NE(row[j].id, i);
                    EXPECT_TRUE(std::isfinite(row[j].distance));
                    EXPECT_EQ(
                        QGConstructionTestAccess::encoded_neighbors(graph, i)[j], row[j].id
                    );
                    if (bits != 0) {
                        const auto expected =
                            QGConstructionTestAccess::estimate(graph, i, row[j].id);
                        EXPECT_NEAR(row[j].distance, expected[0], expected[1]);
                    }
                }
            }
            std::array<PID, 10> ids{}, loaded_ids{};
            std::array<float, 10> distances{}, loaded_distances{};
            graph.search_batch_with_ef(
                query.data(), 1, 10, ids.data(), distances.data(), 96
            );
            for (size_t j = 0; j < ids.size(); ++j) {
                EXPECT_LT(ids[j], kCount);
                EXPECT_TRUE(std::isfinite(distances[j]));
            }
            const rabitq_test::TempFile path_file("rabitq_qg_seeded.index");
            const std::string& path = path_file.path();
            graph.save(path.c_str());
            QuantizedGraph<float> loaded;
            loaded.load(path.c_str());
            loaded.search_batch_with_ef(
                query.data(), 1, 10, loaded_ids.data(), loaded_distances.data(), 96
            );
            EXPECT_EQ(ids, loaded_ids);
            EXPECT_EQ(distances, loaded_distances);
            EXPECT_EQ(graph.entry_point(), loaded.entry_point());
        }
    }
}

TEST(QgConstructionTest, RejectsInvalidSeedStructureAndIds) {
    constexpr size_t kCount = 33, kDim = 64;
    std::vector<float> data(kCount * kDim, 0.1F);
    QuantizedGraph<float> graph(kCount, kDim, 32);
    const auto reject = [&](const std::vector<size_t>& offsets,
                            const std::vector<PID>& edges,
                            const char* message) {
        try {
            auto builder = QGConstructionTestAccess::from_graph(
                graph, 32, data.data(), offsets, edges, 1
            );
            FAIL() << "Invalid seed accepted";
        } catch (const std::invalid_argument& error) {
            EXPECT_STREQ(error.what(), message);
        }
    };
    reject({}, {}, "QuantizedGraph seed graph offsets must delimit every vertex");
    std::vector<size_t> offsets(kCount + 1, 0);
    offsets.back() = 1;
    reject(offsets, {}, "QuantizedGraph seed graph offsets must delimit every vertex");
    offsets.back() = 0;
    offsets[1] = 1;
    reject(
        offsets,
        {},
        "QuantizedGraph seed graph row exceeds degree bound or has invalid offsets"
    );
    std::fill(offsets.begin() + 1, offsets.end(), 1);
    reject(
        offsets, {kCount}, "QuantizedGraph seed graph IDs must be in range and exclude self"
    );
    reject(offsets, {0}, "QuantizedGraph seed graph IDs must be in range and exclude self");
    std::fill(offsets.begin() + 1, offsets.end(), 33);
    reject(
        offsets,
        std::vector<PID>(33, 1),
        "QuantizedGraph seed graph row exceeds degree bound or has invalid offsets"
    );
}

TEST(QgConfigurationTest, RejectsDegreeNotAlignedForFastScan) {
    EXPECT_THROW(
        (QuantizedGraph<float>(64, 64, 16, METRIC_L2, RotatorType::MatrixRotator)),
        std::invalid_argument
    );
}

TEST(QgConfigurationTest, RejectsDegreeThatCannotExcludeSelf) {
    EXPECT_THROW(
        (QuantizedGraph<float>(32, 64, 32, METRIC_L2, RotatorType::MatrixRotator)),
        std::invalid_argument
    );
}

TEST(QgConfigurationTest, AcceptsOnlySupportedVectorQuantizationBits) {
    EXPECT_NO_THROW(
        (QuantizedGraph<float>(33, 64, 32, METRIC_L2, RotatorType::MatrixRotator, 0))
    );
    EXPECT_NO_THROW(
        (QuantizedGraph<float>(33, 64, 32, METRIC_L2, RotatorType::MatrixRotator, 4))
    );
    EXPECT_NO_THROW(
        (QuantizedGraph<float>(33, 64, 32, METRIC_L2, RotatorType::MatrixRotator, 8))
    );
    EXPECT_THROW(
        (QuantizedGraph<float>(33, 64, 32, METRIC_L2, RotatorType::MatrixRotator, 6)),
        std::invalid_argument
    );
}

TEST(QgConfigurationTest, RejectsUnsupportedMetric) {
    EXPECT_THROW(
        (QuantizedGraph<float>(
            33, 64, 32, static_cast<MetricType>(255), RotatorType::MatrixRotator
        )),
        std::invalid_argument
    );
}

TEST(QgConfigurationTest, RejectsZeroDimension) {
    EXPECT_THROW(
        (QuantizedGraph<float>(33, 0, 32, METRIC_L2, RotatorType::MatrixRotator)),
        std::invalid_argument
    );
}

TEST(QgConfigurationTest, RejectsOutOfRangeEntryPoint) {
    QuantizedGraph<float> graph(33, 64, 32);
    EXPECT_THROW(
        graph.finish_build(
            QGConstructionTestAccess::build_key(), 33, 64, QGInitialization::Random
        ),
        std::invalid_argument
    );
    // A rejected build publishes nothing.
    EXPECT_EQ(graph.num_points(), 0U);
    EXPECT_FALSE(graph.ef_construction().has_value());
    EXPECT_FALSE(graph.initialization().has_value());
    EXPECT_NO_THROW(graph.finish_build(
        QGConstructionTestAccess::build_key(), 32, 64, QGInitialization::Random
    ));
    EXPECT_EQ(graph.entry_point(), 32U);
    EXPECT_EQ(graph.ef_construction(), 64U);
}

TEST(QgFormat2Test, RecordsTheSeedAndConstructionSettings) {
    constexpr size_t kCount = 65, kDim = 64, kDegree = 32;
    std::vector<float> data(kCount * kDim);
    std::mt19937 generator(5);
    std::normal_distribution<float> normal;
    for (auto& value : data) {
        value = normal(generator);
    }
    const rabitq_test::TempFile path_file("rabitq_qg_format2.index");
    const std::string& path = path_file.path();
    for (const size_t bits : {0UL, 4UL, 8UL}) {
        SCOPED_TRACE(bits);
        QuantizedGraph<float> source(
            kCount, kDim, kDegree, METRIC_L2, RotatorType::FhtKacRotator, bits, 7
        );
        QGBuilder builder(source, 40, data.data(), 1, QGInitialization::Random, 7);
        builder.build();
        source.save(path.c_str());

        const auto saved = rabitq_test::read_format2_file(
            path, rabitq_test::format2::IndexKind::SymphonyQg, rabitq_test::kQgSections
        );
        EXPECT_EQ(saved.header.code_bits, bits);
        EXPECT_EQ(
            saved.header.raw_type,
            bits == 0 ? rabitq_test::format2::RawType::Float32
                      : rabitq_test::format2::RawType::None
        );
        std::vector<uint32_t> kinds;
        for (const auto& entry : saved.sections) {
            kinds.push_back(entry.first.kind);
        }
        const std::vector<uint32_t> expected_kinds =
            bits == 0 ? std::vector<uint32_t>{1, 768, 770}
                      : std::vector<uint32_t>{1, 768, 769, 770};
        EXPECT_EQ(kinds, expected_kinds);

        QuantizedGraph<float> loaded;
        loaded.load(path.c_str());
        EXPECT_EQ(loaded.seed(), std::optional<uint32_t>(7));
        EXPECT_EQ(loaded.ef_construction(), std::optional<size_t>(40));
        EXPECT_EQ(loaded.initialization(), std::optional(QGInitialization::Random));
        EXPECT_EQ(loaded.quantization_bits(), bits);
        std::vector<PID> expected(5), actual(5);
        std::vector<float> expected_distances(5), actual_distances(5);
        source.search_batch_with_ef(
            data.data(), 1, 5, expected.data(), expected_distances.data(), 64
        );
        loaded.search_batch_with_ef(
            data.data(), 1, 5, actual.data(), actual_distances.data(), 64
        );
        EXPECT_EQ(actual, expected);
        EXPECT_EQ(actual_distances, expected_distances);

        // A graph without a builder or a recorded seed stores them as unknown.
        QuantizedGraph<float> unknown;
        EXPECT_FALSE(unknown.seed().has_value());
        EXPECT_FALSE(unknown.ef_construction().has_value());
        EXPECT_FALSE(unknown.initialization().has_value());
    }
}

TEST(QgCosineTest, MatchesInnerProductOverNormalizedVectors) {
    constexpr size_t kCount = 130, kDim = 65, kDegree = 32, kQueries = 4, kTopK = 10;
    std::vector<float> raw((kCount + kQueries) * kDim);
    std::mt19937 generator(43);
    std::normal_distribution<float> normal;
    for (auto& value : raw) {
        value = normal(generator);
    }
    const auto rows = rabitq_test::rescaled_rows(raw, kDim);
    const std::vector<float> points(rows.begin(), rows.begin() + kCount * kDim);
    const std::vector<float> queries(rows.begin() + kCount * kDim, rows.end());
    const auto unit_points = rabitq_test::normalized_rows(points, kDim);
    const auto unit_queries = rabitq_test::normalized_rows(queries, kDim);
    const rabitq_test::TempFile cosine_file("rabitq_qg_cosine.index");
    const rabitq_test::TempFile ip_file("rabitq_qg_cosine_ip.index");
    const rabitq_test::TempFile damaged_file("rabitq_qg_cosine_damaged.index");
    for (const size_t bits : {0UL, 4UL, 8UL}) {
        for (const auto init : {QGInitialization::PiPNN, QGInitialization::Random}) {
            SCOPED_TRACE(std::to_string(bits) + " bits, init " + std::to_string(int(init)));
            QuantizedGraph<float> cosine(
                kCount, kDim, kDegree, METRIC_COSINE, RotatorType::FhtKacRotator, bits, 7
            );
            QGBuilder(cosine, 40, points.data(), 1, init, 7).build();
            QuantizedGraph<float> ip(
                kCount, kDim, kDegree, METRIC_IP, RotatorType::FhtKacRotator, bits, 7
            );
            QGBuilder(ip, 40, unit_points.data(), 1, init, 7).build();
            EXPECT_EQ(cosine.metric_type(), METRIC_COSINE);

            cosine.save(cosine_file.path().c_str());
            ip.save(ip_file.path().c_str());
            rabitq_test::expect_same_sections_except_metric(
                cosine_file.path(),
                ip_file.path(),
                rabitq_test::format2::IndexKind::SymphonyQg,
                rabitq_test::kQgSections
            );
            QuantizedGraph<float> loaded;
            loaded.load(cosine_file.path().c_str());
            EXPECT_EQ(loaded.metric_type(), METRIC_COSINE);

            std::vector<PID> expected(kQueries * kTopK);
            std::vector<float> expected_distances(expected.size());
            ip.search_batch_with_ef(
                unit_queries.data(),
                kQueries,
                kTopK,
                expected.data(),
                expected_distances.data(),
                64,
                1
            );
            for (QuantizedGraph<float>* index : {&cosine, &loaded}) {
                std::vector<PID> ids(expected.size());
                std::vector<float> distances(expected.size());
                index->search_batch_with_ef(
                    queries.data(), kQueries, kTopK, ids.data(), distances.data(), 64, 2
                );
                EXPECT_EQ(ids, expected);
                EXPECT_EQ(distances, expected_distances);
                index->search_batch_with_ef(
                    queries.data(), 1, kTopK, ids.data(), distances.data(), 64
                );
                EXPECT_TRUE(std::equal(ids.begin(), ids.begin() + kTopK, expected.begin()));
                EXPECT_TRUE(
                    std::equal(
                        distances.begin(),
                        distances.begin() + kTopK,
                        expected_distances.begin()
                    )
                );
            }

            // A failed load keeps the metric; loading an inner-product file replaces it.
            {
                std::ofstream damaged(damaged_file.path(), std::ios::binary);
                damaged << "not an index";
            }
            EXPECT_THROW(loaded.load(damaged_file.path().c_str()), std::runtime_error);
            EXPECT_EQ(loaded.metric_type(), METRIC_COSINE);
            loaded.load(ip_file.path().c_str());
            EXPECT_EQ(loaded.metric_type(), METRIC_IP);
        }
    }
}

TEST(QgCosineTest, ZeroQueryHasDistanceOne) {
    constexpr size_t kCount = 65, kDim = 64, kDegree = 32;
    std::vector<float> data(kCount * kDim);
    std::mt19937 generator(44);
    std::normal_distribution<float> normal;
    for (auto& value : data) {
        value = normal(generator);
    }
    // Raw vectors give exact distances.
    QuantizedGraph<float> index(
        kCount, kDim, kDegree, METRIC_COSINE, RotatorType::FhtKacRotator, 0, 7
    );
    QGBuilder(index, 40, data.data(), 1, QGInitialization::Random, 7).build();
    const std::vector<float> zero(kDim, 0.0F);
    std::vector<PID> ids(10);
    std::vector<float> distances(10);
    index.search_batch_with_ef(zero.data(), 1, 10, ids.data(), distances.data(), 64, 1);
    EXPECT_EQ(distances, std::vector<float>(10, 1.0F));
}

TEST(QgFormat2Test, RejectsContentsThatDoNotFitTheGraph) {
    constexpr size_t kCount = 65, kDim = 64, kDegree = 32;
    std::vector<float> data(kCount * kDim, 0.5F);
    for (size_t i = 0; i < data.size(); ++i) {
        data[i] = static_cast<float>((i * 13) % 17) / 8.0F;
    }
    const rabitq_test::TempFile path_file("rabitq_qg_format2_reject.index");
    const std::string& path = path_file.path();
    QuantizedGraph<float> source(
        kCount, kDim, kDegree, METRIC_IP, RotatorType::FhtKacRotator, 4, 3
    );
    QGBuilder builder(source, 40, data.data(), 1, QGInitialization::PiPNN, 3);
    builder.build();
    source.save(path.c_str());
    const auto saved = rabitq_test::read_format2_file(
        path, rabitq_test::format2::IndexKind::SymphonyQg, rabitq_test::kQgSections
    );
    QuantizedGraph<float> target;
    target.load(path.c_str());
    const auto expect_rejected =
        [&](const char* name, auto edit, const std::string& message) {
            SCOPED_TRACE(name);
            auto damaged = saved;
            edit(damaged);
            rabitq_test::write_format2_file(path, damaged);
            try {
                target.load(path.c_str());
                ADD_FAILURE() << "accepted";
            } catch (const std::runtime_error& error) {
                EXPECT_EQ(std::string(error.what()), message);
            }
            EXPECT_EQ(target.num_vertices(), kCount);
        };
    const auto params = [](auto& c) {
        return reinterpret_cast<uint8_t*>(c.bytes(768).data());
    };
    expect_rejected(
        "missing centroid",
        [](auto& c) { c.remove(769); },
        "QuantizedGraph index file has no section kind 769"
    );
    expect_rejected(
        "corrupt rotator",
        [](auto& c) { c.bytes(1)[70] ^= 1; },
        "QuantizedGraph index file has an invalid rotator (data checksum mismatch "
        "(corrupt blob))"
    );
    expect_rejected(
        "raw vectors with a centroid",
        [](auto& c) {
            c.header.code_bits = 0;
            c.header.raw_type = rabitq_test::format2::RawType::Float32;
        },
        "QuantizedGraph index file has a centroid but stores raw vectors"
    );
    expect_rejected(
        "unknown initialization",
        [&](auto& c) { rabitq_test::format2::put_u32(params(c) + 24, 3); },
        "QuantizedGraph index file has invalid graph parameters"
    );
    expect_rejected(
        "entry point out of range",
        [&](auto& c) { rabitq_test::format2::put_u64(params(c) + 8, kCount); },
        "QuantizedGraph index file has invalid graph parameters"
    );
    expect_rejected(
        "degree bound",
        [&](auto& c) { rabitq_test::format2::put_u64(params(c), 48); },
        "QuantizedGraph index file is invalid: QuantizedGraph degree bound must be a "
        "positive multiple of 32"
    );
    expect_rejected(
        "seed above 32 bits",
        [](auto& c) { c.header.seed = uint64_t{1} << 40; },
        "QuantizedGraph index file has a seed above 32 bits"
    );
    expect_rejected(
        "short records",
        [](auto& c) { c.bytes(770).pop_back(); },
        "QuantizedGraph index file section kind 770 has " +
            std::to_string(rabitq_test::Format2Contents(saved).bytes(770).size() - 1) +
            " bytes; expected " +
            std::to_string(rabitq_test::Format2Contents(saved).bytes(770).size())
    );
    expect_rejected(
        "neighbor out of range",
        [&](auto& c) {
            std::string& records = c.bytes(770);
            // The last 4 bytes are the last vertex's last neighbor ID.
            rabitq_test::format2::put_u32(
                reinterpret_cast<uint8_t*>(records.data()) + records.size() - 4, kCount
            );
        },
        "QuantizedGraph neighbor ID is invalid"
    );
    expect_rejected(
        "1-bit codes",
        [](auto& c) { c.header.code_bits = 1; },
        "QuantizedGraph index file stores neither raw vectors nor 4- or 8-bit codes with "
        "32-bit IDs"
    );
}

TEST(QgFormat2Test, UnknownReadOnlyFeaturesAllowSearchUntilRebuilt) {
    constexpr size_t kCount = 65, kDim = 64, kDegree = 32;
    std::vector<float> data(kCount * kDim);
    for (size_t i = 0; i < data.size(); ++i) {
        data[i] = static_cast<float>((i * 7) % 23) / 8.0F;
    }
    const rabitq_test::TempFile path_file("rabitq_qg_format2_read_only.index");
    const std::string& path = path_file.path();
    QuantizedGraph<float> source(
        kCount, kDim, kDegree, METRIC_L2, RotatorType::FhtKacRotator, 8, 2
    );
    QGBuilder(source, 40, data.data(), 1, QGInitialization::PiPNN, 2).build();
    source.save(path.c_str());
    rabitq_test::patch_format2_header(path, 24, 1, 8);  // an unknown ro_compat bit

    QuantizedGraph<float> loaded;
    ASSERT_NO_THROW(loaded.load(path.c_str()));
    std::vector<PID> ids(5);
    std::vector<float> distances(5);
    ASSERT_NO_THROW(
        loaded.search_batch_with_ef(data.data(), 1, 5, ids.data(), distances.data(), 64)
    );
    try {
        loaded.save(path.c_str());
        ADD_FAILURE() << "save was allowed";
    } catch (const std::logic_error& error) {
        EXPECT_STREQ(
            error.what(),
            "QuantizedGraph was loaded from a file with features this release cannot "
            "update, so it cannot save"
        );
    }
    // A builder that rejects its data before using it changes nothing: the graph still
    // searches as it did, keeps the settings its file recorded, and still refuses to save.
    auto bad_data = data;
    bad_data[3] = std::numeric_limits<float>::quiet_NaN();
    EXPECT_THROW(
        QGBuilder(loaded, 33, bad_data.data(), 1, QGInitialization::Random, 2),
        std::invalid_argument
    );
    EXPECT_EQ(loaded.ef_construction(), 40U);
    EXPECT_EQ(loaded.initialization(), QGInitialization::PiPNN);
    std::vector<PID> again(5);
    std::vector<float> again_distances(5);
    ASSERT_NO_THROW(loaded.search_batch_with_ef(
        data.data(), 1, 5, again.data(), again_distances.data(), 64
    ));
    EXPECT_EQ(again, ids);
    EXPECT_EQ(again_distances, distances);
    EXPECT_THROW(loaded.save(path.c_str()), std::logic_error);
    // A builder replaces the data the unknown features described.
    QGBuilder(loaded, 40, data.data(), 1, QGInitialization::PiPNN, 2).build();
    EXPECT_NO_THROW(loaded.save(path.c_str()));
}

TEST(QgPersistenceTest, RejectsMalformedPayloadWithoutChangingTarget) {
    constexpr size_t kCount = 33;
    constexpr size_t kDim = 64;
    constexpr size_t kDegree = 32;
    std::vector<float> data(kCount * kDim, 0.25F);
    QuantizedGraph<float> source(
        kCount, kDim, kDegree, METRIC_L2, RotatorType::MatrixRotator, 4
    );
    QGBuilder builder(source, kDegree, data.data(), 1);
    builder.build(2);

    const rabitq_test::TempFile path_file("rabitq_qg_malformed.index");
    const std::string& path = path_file.path();
    QuantizedGraph<float> target(65, kDim, kDegree, METRIC_IP);

    source.save(path.c_str());
    std::filesystem::resize_file(path, std::filesystem::file_size(path) - 1);
    EXPECT_THROW(target.load(path.c_str()), std::runtime_error);
    EXPECT_EQ(target.num_vertices(), 65U);
    EXPECT_EQ(target.metric_type(), METRIC_IP);

    // Format-2 header fields that do not fit the graph; the earlier layout's are covered
    // by the historical persistence tests.
    const auto expect_rejected =
        [&](size_t offset, uint64_t value, const std::string& message) {
            source.save(path.c_str());
            rabitq_test::patch_format2_header(path, offset, value, sizeof(uint64_t));
            try {
                target.load(path.c_str());
                ADD_FAILURE() << "accepted: " << message;
            } catch (const std::runtime_error& error) {
                EXPECT_EQ(std::string(error.what()), message);
            }
            EXPECT_EQ(target.num_vertices(), 65U);
            EXPECT_EQ(target.metric_type(), METRIC_IP);
        };
    expect_rejected(
        56, kDim * 2, "QuantizedGraph index file rotator does not match its dimensions"
    );
    expect_rejected(
        88,
        uint64_t{1} << 32,
        "QuantizedGraph index file is invalid: QuantizedGraph point count exceeds the "
        "search-buffer ID limit"
    );

    // Settings within their limits whose records exceed size_t: 2**31 points with a
    // degree bound of 2**30.
    source.save(path.c_str());
    std::string params = rabitq_test::read_format2_section(
        path, rabitq_test::format2::IndexKind::SymphonyQg, rabitq_test::kQgSections, 768
    );
    rabitq_test::format2::put_u64(
        reinterpret_cast<uint8_t*>(params.data()), uint64_t{1} << 30
    );
    rabitq_test::replace_format2_section(
        path,
        rabitq_test::format2::IndexKind::SymphonyQg,
        rabitq_test::kQgSections,
        768,
        params
    );
    rabitq_test::patch_format2_header(path, 88, uint64_t{1} << 31, sizeof(uint64_t));
    try {
        target.load(path.c_str());
        ADD_FAILURE() << "accepted records too large to address";
    } catch (const FormatError& error) {
        EXPECT_STREQ(
            error.what(), "QuantizedGraph index file describes records too large to address"
        );
    }
    EXPECT_EQ(target.num_vertices(), 65U);

    if (std::filesystem::exists("/dev/full")) {
        EXPECT_THROW(source.save("/dev/full"), std::ios_base::failure);
    }

    QGConstructionTestAccess::set_encoded_neighbor(source, 0, 0, kCount);
    source.save(path.c_str());
    EXPECT_THROW(target.load(path.c_str()), std::runtime_error);
    EXPECT_EQ(target.num_vertices(), 65U);
    EXPECT_EQ(target.metric_type(), METRIC_IP);
}

TEST(QgPersistenceTest, PreservesNewAndLegacyPaddedDomains) {
    constexpr size_t kCount = 33, kDim = 65, kDegree = 32;
    std::vector<float> data(kCount * kDim);
    for (size_t i = 0; i < data.size(); ++i) {
        data[i] = std::sin(static_cast<float>(i) * 0.13F);
    }
    const rabitq_test::TempFile path_file("rabitq_qg_padding.index");
    const std::string& path = path_file.path();
    for (auto metric : {METRIC_L2, METRIC_IP}) {
        for (auto rotator :
             {RotatorType::FhtBlockRotator,
              RotatorType::FhtKacRotator,
              RotatorType::MatrixRotator}) {
            for (size_t bits : {0U, 4U, 8U}) {
                for (bool legacy : {false, true}) {
                    SCOPED_TRACE(::testing::Message() << bits << '/' << legacy);
                    QuantizedGraph<float> source(
                        kCount, kDim, kDegree, metric, rotator, bits
                    );
                    EXPECT_EQ(source.padded_dim(), 96U);
                    if (legacy) {
                        // The raw and version-1 quantized file layouts are unchanged.
                        // Recreate their original 64-padded rotation, codes, and rows;
                        // FHT/block, which they predate, checks the same padding.
                        QGConstructionTestAccess::use_legacy_padding(source);
                    }
                    QGBuilder builder(source, kDegree, data.data(), 1);
                    builder.build(2);
                    std::array<PID, 5> expected_ids{}, actual_ids{};
                    std::array<float, 5> expected_distances{}, actual_distances{};
                    source.search_batch_with_ef(
                        data.data(),
                        1,
                        5,
                        expected_ids.data(),
                        expected_distances.data(),
                        kCount
                    );
                    source.save(path.c_str());
                    QuantizedGraph<float> loaded;
                    loaded.load(path.c_str());
                    EXPECT_EQ(loaded.padded_dim(), legacy ? 128U : 96U);
                    EXPECT_EQ(
                        QGConstructionTestAccess::rows(source),
                        QGConstructionTestAccess::rows(loaded)
                    );
                    loaded.search_batch_with_ef(
                        data.data(),
                        1,
                        5,
                        actual_ids.data(),
                        actual_distances.data(),
                        kCount
                    );
                    EXPECT_EQ(actual_ids, expected_ids);
                    EXPECT_EQ(actual_distances, expected_distances);
                    loaded.save(path.c_str());
                    loaded.load(path.c_str());
                    EXPECT_EQ(loaded.padded_dim(), source.padded_dim());
                }
            }
        }
    }
}

TEST(QgLifecycleTest, DestroysConcreteRotatorThroughBasePointer) {
    QuantizedGraph<float> graph(33, 64, 32, METRIC_L2, RotatorType::MatrixRotator);
    EXPECT_EQ(graph.num_vertices(), 33U);
}

TEST(QgLifecycleTest, RejectsSearchAndSaveBeforeBuild) {
    const rabitq_test::TempFile path_file("rabitq_qg_unbuilt.index");
    const std::string& path = path_file.path();
    std::array<float, 64> query{};
    std::array<PID, 1> ids{};
    std::array<float, 1> distances{};

    QuantizedGraph<float> empty;
    EXPECT_THROW(empty.save(path.c_str()), std::logic_error);
    EXPECT_THROW(
        empty.search_batch_with_ef(query.data(), 1, 1, ids.data(), distances.data(), 1),
        std::logic_error
    );

    QuantizedGraph<float> configured(33, 64, 32);
    EXPECT_THROW(configured.save(path.c_str()), std::logic_error);
    EXPECT_THROW(
        configured.search_batch_with_ef(
            query.data(), 1, 1, ids.data(), distances.data(), 1
        ),
        std::logic_error
    );
    EXPECT_FALSE(std::filesystem::exists(path));
}

TEST(QgLifecycleTest, BuilderDoesNotPublishPartialGraph) {
    constexpr size_t kCount = 33;
    constexpr size_t kDim = 64;
    constexpr size_t kDegree = 32;
    std::vector<float> data(kCount * kDim, 0.25F);
    std::array<float, kDim> query{};
    PID result = 0;
    float distance = 0;

    for (const auto init : {QGInitialization::Random, QGInitialization::PiPNN}) {
        SCOPED_TRACE(static_cast<int>(init));
        const rabitq_test::TempFile path_file("rabitq_qg_partial.index");
        const std::string& path = path_file.path();
        QuantizedGraph<float> graph(kCount, kDim, kDegree);
        QGBuilder builder(graph, kDegree, data.data(), 1, init);
        EXPECT_THROW(graph.save(path.c_str()), std::logic_error);
        EXPECT_THROW(
            graph.search_batch_with_ef(query.data(), 1, 1, &result, &distance, 1),
            std::logic_error
        );
        EXPECT_FALSE(std::filesystem::exists(path));

        builder.build(2);
        EXPECT_NO_THROW(
            graph.search_batch_with_ef(query.data(), 1, 1, &result, &distance, 1)
        );
        EXPECT_NO_THROW(graph.save(path.c_str()));
        EXPECT_TRUE(std::filesystem::exists(path));
    }
}

TEST(QgBuilderMetricTest, UsesInnerProductDistanceToChooseEntryPoint) {
    constexpr size_t kCount = 33;
    constexpr size_t kDim = 64;
    constexpr size_t kDegree = 32;
    std::vector<float> data(kCount * kDim, 0.0F);
    data[0] = 100.0F;

    const std::vector<float> centroid = compute_centroid(data.data(), kCount, kDim, 1);
    const PID expected =
        exact_nn(data.data(), centroid.data(), kCount, kDim, 1, dot_product_dis<float>);
    const PID euclidean_entry =
        exact_nn(data.data(), centroid.data(), kCount, kDim, 1, euclidean_sqr<float>);
    ASSERT_EQ(expected, 0U);
    ASSERT_NE(euclidean_entry, expected);

    QuantizedGraph<float> graph(
        kCount, kDim, kDegree, METRIC_IP, RotatorType::MatrixRotator
    );
    QGBuilder builder(graph, kDegree, data.data(), 1);
    // The graph publishes the entry point its builder chose when the build completes.
    builder.build();

    EXPECT_EQ(graph.entry_point(), expected);
}

TEST(QgEstimatorTest, AccumulatesBeyondUint16Range) {
    constexpr std::array<size_t, 3> kDimensions = {1024, 1088, 2048};

    for (size_t padded_dim : kDimensions) {
        SCOPED_TRACE(padded_dim);

        std::vector<float> query(padded_dim, 1.0F);
        BatchQuery<float> q_obj(query.data(), padded_dim);

        std::vector<char> batch_data(QGBatchDataMap<float>::data_bytes(padded_dim));
        QGBatchDataMap<float> batch_map(batch_data.data(), padded_dim);
        std::fill(
            batch_map.bin_code(),
            batch_map.bin_code() + (padded_dim * fastscan::kBatchSize / 8),
            uint8_t{0xff}
        );
        std::fill_n(batch_map.f_add(), fastscan::kBatchSize, 0.0F);
        std::fill_n(batch_map.f_rescale(), fastscan::kBatchSize, 1.0F);

        int64_t scalar_accumulator = 0;
        for (size_t codebook = 0; codebook < padded_dim / 4; ++codebook) {
            const uint8_t selected_value = q_obj.lut()[(codebook * 16) + 15];
            ASSERT_EQ(selected_value, uint8_t{0xff});
            scalar_accumulator += selected_value;
        }

        const float expected = q_obj.delta() * static_cast<float>(scalar_accumulator) +
                               q_obj.sum_vl_lut() + q_obj.g_k1xsumq();
        std::array<float, fastscan::kBatchSize> estimated{};
        qg_batch_estdist(batch_data.data(), q_obj, padded_dim, estimated.data());

        for (float distance : estimated) {
            EXPECT_FLOAT_EQ(distance, expected);
        }
    }
}

TEST(QgQuantTest, SearchesAndRoundTripsFourAndEightBitIndexes) {
    constexpr size_t kCount = 33;
    constexpr size_t kDim = 64;
    constexpr size_t kDegree = 32;
    std::vector<float> data(kCount * kDim);
    for (size_t i = 0; i < data.size(); ++i) {
        data[i] = std::sin(static_cast<float>(i) * 0.13F) +
                  std::cos(static_cast<float>(i) * 0.07F);
    }

    for (size_t bits : {4U, 8U}) {
        SCOPED_TRACE(bits);
        QuantizedGraph<float> graph(
            kCount, kDim, kDegree, METRIC_L2, RotatorType::MatrixRotator, bits
        );
        {
            QGBuilder builder(graph, kDegree, data.data(), 1);
            builder.build(2);
        }

        std::array<PID, 5> ids{};
        std::array<float, 5> distances{};
        graph.search_batch_with_ef(
            data.data(), 1, ids.size(), ids.data(), distances.data(), kCount
        );
        for (size_t i = 0; i < ids.size(); ++i) {
            EXPECT_LT(ids[i], kCount);
            EXPECT_TRUE(std::isfinite(distances[i]));
        }

        const rabitq_test::TempFile path_file(
            "rabitq_qg_quant_" + std::to_string(bits) + ".index"
        );
        const std::string& path = path_file.path();
        graph.save(path.c_str());
        QuantizedGraph<float> loaded;
        loaded.load(path.c_str());
        EXPECT_TRUE(loaded.is_quantized());
        EXPECT_EQ(loaded.quantization_bits(), bits);

        std::array<PID, 5> loaded_ids{};
        std::array<float, 5> loaded_distances{};
        loaded.search_batch_with_ef(
            data.data(),
            1,
            loaded_ids.size(),
            loaded_ids.data(),
            loaded_distances.data(),
            kCount
        );
        EXPECT_EQ(loaded_ids, ids);
        EXPECT_EQ(loaded_distances, distances);
    }
}

TEST(QgSearchTest, RejectsInvalidKAndEfAndPadsPartialResults) {
    constexpr size_t kCount = 33, kDim = 64, kDegree = 32;
    std::vector<float> data(kCount * kDim);
    for (size_t i = 0; i < data.size(); ++i) {
        data[i] = std::sin(static_cast<float>(i) * 0.11F);
    }
    QuantizedGraph<float> graph(kCount, kDim, kDegree);
    QGBuilder builder(graph, kDegree, data.data(), 1, QGInitialization::Random);
    builder.build(2);

    std::array<PID, kCount + 1> ids{};
    std::array<float, kCount + 1> distances{};
    EXPECT_THROW(
        graph.search_batch_with_ef(data.data(), 1, 1, ids.data(), distances.data(), 0),
        std::invalid_argument
    );
    EXPECT_THROW(
        graph.search_batch_with_ef(data.data(), 1, 5, ids.data(), distances.data(), 4),
        std::invalid_argument
    );
    EXPECT_THROW(
        graph.search_batch_with_ef(data.data(), 1, 0, ids.data(), distances.data(), kCount),
        std::invalid_argument
    );
    EXPECT_THROW(
        graph.search_batch_with_ef(
            data.data(),
            1,
            static_cast<uint32_t>(kCount + 1),
            ids.data(),
            distances.data(),
            kCount
        ),
        std::invalid_argument
    );
    EXPECT_THROW(
        graph.search_batch_with_ef(nullptr, 1, 1, ids.data(), distances.data(), kCount),
        std::invalid_argument
    );
    EXPECT_THROW(
        graph.search_batch_with_ef(data.data(), 1, 1, nullptr, distances.data(), kCount),
        std::invalid_argument
    );
    EXPECT_THROW(
        graph.search_batch_with_ef(data.data(), 1, 1, ids.data(), nullptr, kCount),
        std::invalid_argument
    );

    graph.search_batch_with_ef(
        data.data(), 1, static_cast<uint32_t>(kCount), ids.data(), distances.data(), kCount
    );
    for (size_t i = 0; i < kCount; ++i) {
        EXPECT_LT(ids[i], kCount);
        EXPECT_TRUE(std::isfinite(distances[i]));
    }

    for (PID source = 0; source < kCount; ++source) {
        for (size_t lane = 0; lane < kDegree; ++lane) {
            QGConstructionTestAccess::set_encoded_neighbor(graph, source, lane, 0);
        }
    }
    // Every edge now leads to point 0, so a search reaches fewer than k points and
    // pads the remaining slots.
    ids.fill(0);
    distances.fill(-123.0F);
    graph.search_batch_with_ef(data.data(), 1, 3, ids.data(), distances.data(), 3);
    const auto found = static_cast<size_t>(std::count_if(
        distances.begin(), distances.begin() + 3, [](float d) { return std::isfinite(d); }
    ));
    ASSERT_LT(found, 3U);
    for (size_t i = 0; i < 3; ++i) {
        if (i < found) {
            EXPECT_LT(ids[i], kCount);
        } else {
            EXPECT_EQ(ids[i], kPidMax);
            EXPECT_TRUE(std::isinf(distances[i]));
        }
    }
    EXPECT_EQ(distances[3], -123.0F);  // Slots beyond k are untouched.
}

TEST(QgSearchTest, BatchAndParallelQueriesMatchSerialAcrossIndexesAndSettings) {
    constexpr size_t kNumQueries = 9;
    constexpr size_t kTopK = 5;
    for (size_t bits : {0U, 4U, 8U}) {
        for (auto metric : {METRIC_L2, METRIC_IP}) {
            for (size_t dim : {65U, 128U}) {
                const size_t num_points = dim + 64;
                std::vector<float> data(num_points * dim);
                std::vector<float> queries(kNumQueries * dim);
                for (size_t i = 0; i < data.size(); ++i) {
                    data[i] = std::sin(static_cast<float>(i) * 0.13F);
                }
                for (size_t i = 0; i < queries.size(); ++i) {
                    queries[i] = std::cos(static_cast<float>(i) * 0.07F);
                }
                QuantizedGraph<float> graph(
                    num_points, dim, 32, metric, RotatorType::FhtKacRotator, bits
                );
                {
                    QGBuilder builder(graph, 64, data.data(), 1);
                    builder.build(2);
                }
                for (size_t ef : {16U, 64U, 128U}) {
                    std::array<PID, kNumQueries * kTopK> serial_ids{};
                    std::array<float, kNumQueries * kTopK> serial_distances{};
                    for (size_t i = 0; i < kNumQueries; ++i) {
                        graph.search_batch_with_ef(
                            queries.data() + (i * dim),
                            1,
                            kTopK,
                            serial_ids.data() + (i * kTopK),
                            serial_distances.data() + (i * kTopK),
                            ef
                        );
                    }
                    for (int threads : {2, 4}) {
                        SCOPED_TRACE(threads);
                        std::array<PID, kNumQueries * kTopK> ids{};
                        std::array<float, kNumQueries * kTopK> distances{};
#pragma omp parallel for num_threads(threads) schedule(dynamic)
                        for (std::ptrdiff_t query_index = 0;
                             query_index < static_cast<std::ptrdiff_t>(kNumQueries);
                             ++query_index) {
                            const size_t i = static_cast<size_t>(query_index);
                            graph.search_batch_with_ef(
                                queries.data() + (i * dim),
                                1,
                                kTopK,
                                ids.data() + (i * kTopK),
                                distances.data() + (i * kTopK),
                                ef
                            );
                        }
                        EXPECT_EQ(ids, serial_ids);
                        EXPECT_EQ(distances, serial_distances);
                    }
                    for (size_t threads : {0U, 1U, 4U}) {
                        SCOPED_TRACE(threads);
                        std::array<PID, kNumQueries * kTopK> ids{};
                        std::array<float, kNumQueries * kTopK> distances{};
                        graph.search_batch_with_ef(
                            queries.data(),
                            kNumQueries,
                            kTopK,
                            ids.data(),
                            distances.data(),
                            ef,
                            threads
                        );
                        EXPECT_EQ(ids, serial_ids);
                        EXPECT_EQ(distances, serial_distances);
                        std::fill_n(ids.data(), kTopK, kPidMax);
                        std::fill_n(distances.data(), kTopK, -123.0F);
                        graph.search_batch_with_ef(
                            queries.data(),
                            1,
                            kTopK,
                            ids.data(),
                            distances.data(),
                            ef,
                            threads
                        );
                        EXPECT_EQ(ids, serial_ids);
                        EXPECT_EQ(distances, serial_distances);
                    }
                }
            }
        }
    }
}

TEST(QgSearchTest, BatchSearchValidatesBuffersSizesAndState) {
    QuantizedGraph<float> graph(97, 65, 32, METRIC_L2, RotatorType::FhtKacRotator, 0, 42);
    std::vector<float> data(97 * 65, 0.1F), distances(97);
    std::vector<PID> ids(97);
    EXPECT_NO_THROW(graph.search_batch_with_ef(nullptr, 0, 0, nullptr, nullptr, 0));
    EXPECT_THROW(
        graph.search_batch_with_ef(data.data(), 1, 1, ids.data(), distances.data(), 64),
        std::logic_error
    );
    QGBuilder builder(graph, 64, data.data(), 1);
    builder.build();
    size_t ef = 0;
    const auto reject = [&](const float* queries,
                            size_t count,
                            uint32_t k,
                            PID* output,
                            float* output_distances,
                            const char* message) {
        try {
            graph.search_batch_with_ef(queries, count, k, output, output_distances, ef, 4);
            FAIL() << "Invalid batch search accepted";
        } catch (const std::invalid_argument& error) {
            EXPECT_STREQ(error.what(), message);
        }
    };
    reject(
        data.data(),
        2,
        1,
        ids.data(),
        distances.data(),
        "QuantizedGraph ef must be at least k"
    );
    ef = 64;
    reject(
        nullptr,
        2,
        1,
        ids.data(),
        distances.data(),
        "QuantizedGraph search buffers must not be null"
    );
    reject(
        data.data(),
        2,
        1,
        nullptr,
        distances.data(),
        "QuantizedGraph search buffers must not be null"
    );
    reject(
        data.data(),
        2,
        1,
        ids.data(),
        nullptr,
        "QuantizedGraph search buffers must not be null"
    );
    reject(
        data.data(),
        2,
        0,
        ids.data(),
        distances.data(),
        "QuantizedGraph k must be between 1 and 2^31"
    );
    ef = 1;
    reject(
        data.data(),
        2,
        2,
        ids.data(),
        distances.data(),
        "QuantizedGraph ef must be at least k"
    );
    try {
        graph.search_batch_with_ef(
            data.data(),
            std::numeric_limits<size_t>::max(),
            1,
            ids.data(),
            distances.data(),
            1
        );
        FAIL() << "Oversized batch search accepted";
    } catch (const std::length_error& error) {
        EXPECT_STREQ(error.what(), "QuantizedGraph query batch is too large");
    }
    const size_t oversized_output =
        std::numeric_limits<size_t>::max() / sizeof(float) / 97 + 1;
    EXPECT_THROW(
        graph.search_batch_with_ef(
            data.data(), oversized_output, 97, ids.data(), distances.data(), 97
        ),
        std::length_error
    );
}

TEST(QgSearchTest, ConcurrentBatchCallsMatchIndividualQueries) {
    constexpr size_t kDim = 65, kCount = 65, kNumQueries = 9, kTopK = 3;
    std::vector<float> data(kCount * kDim);
    for (size_t i = 0; i < data.size(); ++i) {
        data[i] = std::sin(static_cast<float>(i) * 0.19F);
    }
    QuantizedGraph<float> graph(
        kCount, kDim, 32, METRIC_IP, RotatorType::FhtKacRotator, 8, 42
    );
    QGBuilder builder(graph, 64, data.data(), 1);
    builder.build();
    std::vector<PID> expected(2 * kNumQueries * kTopK), actual(expected.size(), kPidMax);
    std::vector<float> expected_distances(expected.size()), distances(expected.size());
    for (size_t i = 0; i < 2 * kNumQueries; ++i) {
        graph.search_batch_with_ef(
            data.data() + i * kDim,
            1,
            kTopK,
            expected.data() + i * kTopK,
            expected_distances.data() + i * kTopK,
            48
        );
    }
    const auto search = [&](size_t start) {
        graph.search_batch_with_ef(
            data.data() + start * kDim,
            kNumQueries,
            kTopK,
            actual.data() + start * kTopK,
            distances.data() + start * kTopK,
            48,
            2
        );
    };
    auto first = std::async(std::launch::async, search, 0);
    auto second = std::async(std::launch::async, search, kNumQueries);
    first.get();
    second.get();
    EXPECT_EQ(actual, expected);
    EXPECT_EQ(distances, expected_distances);
}

}  // namespace
}  // namespace rabitqlib::symqg

namespace rabitqlib::symqg {
TEST(QgSearchTest, ScratchSearchRequiresAResultPoolOfCapacityK) {
    QuantizedGraph<float> graph(66, 64, 32, METRIC_L2, RotatorType::FhtKacRotator, 0, 42);
    std::vector<float> data(66 * 64, 0.0F);
    for (size_t i = 0; i < data.size(); ++i) {
        data[i] = std::sin(static_cast<float>(i) * 0.37F);
    }
    QGBuilder builder(graph, 66, data.data(), 1, 42);
    builder.build(2);
    std::vector<PID> ids(10, 0);
    std::vector<float> distances(10, -1.0F), rotated(64), estimates(32), lut(256);
    BatchQuery<float> query;
    buffer::SearchBuffer<float> search(64);
    VisitedSet visited(66, 66);
    for (size_t capacity : {4U, 64U}) {
        SCOPED_TRACE(capacity);
        buffer::SearchBuffer<float> result(capacity);
        try {
            graph.search_with_scratch(
                data.data(),
                10,
                ids.data(),
                distances.data(),
                rotated.data(),
                estimates.data(),
                lut.data(),
                query,
                search,
                result,
                visited
            );
            FAIL() << "a result pool of the wrong capacity was accepted";
        } catch (const std::invalid_argument& error) {
            EXPECT_STREQ(error.what(), "QuantizedGraph result pool capacity must equal k");
        }
        EXPECT_TRUE(std::all_of(ids.begin(), ids.end(), [](PID id) { return id == 0; }));
    }
}

TEST(QgSearchTest, SearchPadsIncompleteResults) {
    // Two disconnected halves: a search reaches only the 33 points of one half.
    QuantizedGraph<float> graph(66, 64, 32, METRIC_L2, RotatorType::FhtKacRotator, 0, 42);
    std::vector<float> data(66 * 64, 0.0F);
    QGBuilder builder(graph, 66, data.data(), 1, 42);
    builder.build(2);
    QGConstructionTestAccess::disconnect(graph);
    const auto expect_padded = [](const PID* ids, const float* distances) {
        for (size_t i = 0; i < 66; ++i) {
            SCOPED_TRACE(i);
            if (i < 33) {
                EXPECT_LT(ids[i], 66U);
                EXPECT_TRUE(std::isfinite(distances[i]));
            } else {
                EXPECT_EQ(ids[i], kPidMax);
                EXPECT_TRUE(std::isinf(distances[i]));
            }
        }
    };
    std::vector<PID> ids(66, 0);
    std::vector<float> distances(66, -1.0F), rotated(64), estimates(32), lut(256);
    graph.search_batch_with_ef(data.data(), 1, 66, ids.data(), distances.data(), 66);
    expect_padded(ids.data(), distances.data());

    std::fill(ids.begin(), ids.end(), 0);
    std::fill(distances.begin(), distances.end(), -1.0F);
    BatchQuery<float> query;
    buffer::SearchBuffer<float> search(66), result(66);
    VisitedSet visited(66, 66);
    graph.search_with_scratch(
        data.data(),
        66,
        ids.data(),
        distances.data(),
        rotated.data(),
        estimates.data(),
        lut.data(),
        query,
        search,
        result,
        visited
    );
    expect_padded(ids.data(), distances.data());

    for (size_t threads : {1U, 4U}) {
        SCOPED_TRACE(threads);
        std::vector<PID> batch_ids(2 * 66, 0);
        std::vector<float> batch_distances(2 * 66, -1.0F);
        graph.search_batch_with_ef(
            data.data(), 2, 66, batch_ids.data(), batch_distances.data(), 66, threads
        );
        expect_padded(batch_ids.data(), batch_distances.data());
        expect_padded(batch_ids.data() + 66, batch_distances.data() + 66);
    }
}

TEST(QgSearchTest, ScratchSearchTakesEfFromTheSearchPool) {
    constexpr size_t kCount = 129, kDim = 65, kTopK = 5;
    std::mt19937 random(27);
    std::normal_distribution<float> value;
    std::vector<float> data(kCount * kDim);
    for (auto& x : data) {
        x = value(random);
    }
    QuantizedGraph<float> graph(
        kCount, kDim, 32, METRIC_L2, RotatorType::FhtKacRotator, 4, 42
    );
    QGBuilder builder(graph, 64, data.data(), 1, 42);
    builder.build();
    // The window is the search pool's capacity.
    std::vector<float> rotated(graph.padded_dim()), estimates(graph.degree_bound());
    std::vector<float> lut(graph.padded_dim() * 4);
    BatchQuery<float> query;
    buffer::SearchBuffer<float> result(kTopK);
    VisitedSet visited(kCount, kCount / 10);
    const auto scratch_search = [&](buffer::SearchBuffer<float>& search_pool,
                                    const float* point,
                                    PID* ids,
                                    float* distances,
                                    PID hint = kPidMax) {
        graph.search_with_scratch(
            point,
            kTopK,
            ids,
            distances,
            rotated.data(),
            estimates.data(),
            lut.data(),
            query,
            search_pool,
            result,
            visited,
            hint
        );
    };
    for (size_t ef : {kTopK, size_t{32}, kCount}) {
        SCOPED_TRACE(ef);
        buffer::SearchBuffer<float> search_pool(ef);
        for (size_t i = 0; i < 8; ++i) {
            std::array<PID, kTopK> expected{}, actual{};
            std::array<float, kTopK> expected_distances{}, distances{};
            graph.search_batch_with_ef(
                data.data() + i * 7 * kDim,
                1,
                kTopK,
                expected.data(),
                expected_distances.data(),
                ef
            );
            scratch_search(
                search_pool, data.data() + i * 7 * kDim, actual.data(), distances.data()
            );
            EXPECT_EQ(actual, expected);
            EXPECT_EQ(distances, expected_distances);
        }
    }

    std::array<PID, kTopK> ids{};
    std::array<float, kTopK> distances{};
    buffer::SearchBuffer<float> small_pool(kTopK - 1);
    try {
        scratch_search(small_pool, data.data(), ids.data(), distances.data());
        FAIL() << "a search pool smaller than k was accepted";
    } catch (const std::invalid_argument& error) {
        EXPECT_STREQ(error.what(), "QuantizedGraph ef must be at least k");
    }
    buffer::SearchBuffer<float> search_pool(kTopK);
    try {
        scratch_search(
            search_pool, data.data(), ids.data(), distances.data(), static_cast<PID>(kCount)
        );
        FAIL() << "a hint outside the graph was accepted";
    } catch (const std::invalid_argument& error) {
        EXPECT_STREQ(error.what(), "QuantizedGraph search hint is outside the graph");
    }
}
}  // namespace rabitqlib::symqg

namespace rabitqlib::symqg {
TEST(QgSearchTest, ExplicitWindowsAreIndependentAcrossConcurrentCalls) {
    constexpr size_t kCount = 129, kDim = 65, kNumQueries = 13, kTopK = 5;
    std::mt19937 random(314);
    std::normal_distribution<float> value;
    std::vector<float> data(kCount * kDim), queries(kNumQueries * kDim);
    for (auto& x : data) {
        x = value(random);
    }
    for (auto& x : queries) {
        x = value(random);
    }
    for (auto metric : {METRIC_L2, METRIC_IP}) {
        for (size_t bits : {0U, 4U, 8U}) {
            SCOPED_TRACE(metric);
            SCOPED_TRACE(bits);
            QuantizedGraph<float> graph(
                kCount, kDim, 32, metric, RotatorType::FhtKacRotator, bits, 42
            );
            QGBuilder builder(graph, 64, data.data(), 1);
            builder.build();
            std::vector<PID> narrow(kNumQueries * kTopK), wide(narrow.size());
            std::vector<float> narrow_distances(narrow.size()), wide_distances(wide.size());
            graph.search_batch_with_ef(
                queries.data(),
                kNumQueries,
                kTopK,
                narrow.data(),
                narrow_distances.data(),
                kTopK
            );
            graph.search_batch_with_ef(
                queries.data(), kNumQueries, kTopK, wide.data(), wide_distances.data(), 96
            );
            std::promise<void> start;
            const auto ready = start.get_future().share();
            const auto run = [&](size_t ef,
                                 size_t threads,
                                 const auto& expected,
                                 const auto& expected_distances) {
                std::vector<PID> actual(kNumQueries * kTopK);
                std::vector<float> distances(actual.size());
                ready.wait();
                for (size_t i = 0; i < 16; ++i) {
                    graph.search_batch_with_ef(
                        queries.data(),
                        kNumQueries,
                        kTopK,
                        actual.data(),
                        distances.data(),
                        ef,
                        threads
                    );
                    if (actual != expected || distances != expected_distances) {
                        return false;
                    }
                    graph.search_batch_with_ef(
                        queries.data(),
                        1,
                        kTopK,
                        actual.data(),
                        distances.data(),
                        ef,
                        threads
                    );
                    if (!std::equal(
                            actual.begin(), actual.begin() + kTopK, expected.begin()
                        ) ||
                        !std::equal(
                            distances.begin(),
                            distances.begin() + kTopK,
                            expected_distances.begin()
                        )) {
                        return false;
                    }
                }
                return true;
            };
            auto first = std::async(std::launch::async, [&] {
                return run(kTopK, 1, narrow, narrow_distances);
            });
            auto second = std::async(std::launch::async, [&] {
                return run(96, 2, wide, wide_distances);
            });
            start.set_value();
            EXPECT_TRUE(first.get());
            EXPECT_TRUE(second.get());
            EXPECT_THROW(
                graph.search_batch_with_ef(
                    queries.data(),
                    kNumQueries,
                    kTopK,
                    narrow.data(),
                    narrow_distances.data(),
                    1
                ),
                std::invalid_argument
            );
            EXPECT_THROW(
                graph.search_batch_with_ef(
                    queries.data(),
                    kNumQueries,
                    kTopK,
                    narrow.data(),
                    narrow_distances.data(),
                    0
                ),
                std::invalid_argument
            );
            EXPECT_NO_THROW(graph.search_batch_with_ef(nullptr, 0, 0, nullptr, nullptr, 0));
        }
    }
}
}  // namespace rabitqlib::symqg

namespace rabitqlib::symqg {
TEST(QgInputTest, RejectsNonFiniteAndOversizedCoordinatesBeforeMutation) {
    constexpr size_t kCount = 33, kDim = 64;
    std::vector<float> data(kCount * kDim);
    for (size_t i = 0; i < data.size(); ++i) {
        data[i] = std::sin(static_cast<float>(i) * 0.17F);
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

    for (float value : rejected) {
        auto bad_data = data;
        bad_data[kDim + 5] = value;
        for (auto init : {QGInitialization::Random, QGInitialization::PiPNN}) {
            QuantizedGraph<float> graph(kCount, kDim, 32);
            expect_message(
                [&] { QGBuilder(graph, 32, bad_data.data(), 1, init); },
                message_for(value, "QuantizedGraph build data")
            );
            EXPECT_EQ(graph.num_points(), 0U);
        }
    }

    QuantizedGraph<float> graph(kCount, kDim, 32);
    QGBuilder builder(graph, 32, data.data(), 1, QGInitialization::Random);
    builder.build(2);
    const std::vector<float> queries(data.begin(), data.begin() + 2 * kDim);
    std::vector<uint32_t> result_ids(2 * 3);
    std::vector<float> distances(2 * 3);
    for (float value : rejected) {
        auto bad_query = queries;
        bad_query[0] = value;
        expect_message(
            [&] {
                graph.search_batch_with_ef(
                    bad_query.data(), 1, 3, result_ids.data(), distances.data(), 10
                );
            },
            message_for(value, "QuantizedGraph search query")
        );
        auto bad_batch = queries;
        bad_batch[kDim + 1] = value;
        expect_message(
            [&] {
                graph.search_batch_with_ef(
                    bad_batch.data(), 2, 3, result_ids.data(), distances.data(), 10, 1
                );
            },
            message_for(value, "QuantizedGraph search queries")
        );
    }
    auto edge_query = queries;
    edge_query[0] = bound;
    ASSERT_NO_THROW(graph.search_batch_with_ef(
        edge_query.data(), 1, 3, result_ids.data(), distances.data(), 10
    ));
    ASSERT_NO_THROW(graph.search_batch_with_ef(
        edge_query.data(), 2, 3, result_ids.data(), distances.data(), 10, 1
    ));
}
}  // namespace rabitqlib::symqg

namespace rabitqlib::symqg {
TEST(QgConstructionTest, RejectsZeroEfConstruction) {
    constexpr size_t kCount = 33, kDim = 64;
    const std::vector<float> data(kCount * kDim, 0.25F);
    for (auto init : {QGInitialization::Random, QGInitialization::PiPNN}) {
        QuantizedGraph<float> graph(kCount, kDim, 32);
        EXPECT_THROW((QGBuilder(graph, 0, data.data(), 1, init)), std::invalid_argument);
        EXPECT_EQ(graph.num_points(), 0U);
    }
}
}  // namespace rabitqlib::symqg
