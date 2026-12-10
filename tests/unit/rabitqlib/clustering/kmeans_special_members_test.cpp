#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <random>
#include <type_traits>
#include <utility>
#include <vector>

#include "rabitqlib/clustering/qgemeans.hpp"
#include "rabitqlib/clustering/qgkmeans.hpp"
#include "rabitqlib/clustering/rabitqkmeans.hpp"
#include "rabitqlib/index/types.hpp"

namespace rabitqlib {
namespace {

// The models are copyable, and moving them neither copies nor throws, so vectors of
// models grow by moving them.
template <typename Model>
constexpr bool kCopyableAndNothrowMovable =
    std::is_copy_constructible_v<Model> && std::is_copy_assignable_v<Model> &&
    std::is_nothrow_move_constructible_v<Model> && std::is_nothrow_move_assignable_v<Model>;
static_assert(kCopyableAndNothrowMovable<rabitqkmeans::RaBitQKMeans>);
static_assert(kCopyableAndNothrowMovable<qgkmeans::QGKMeans>);
static_assert(kCopyableAndNothrowMovable<qgemeans::QGEMeans>);
// The standalone assigner owns per-thread search state: movable, not copyable.
static_assert(!std::is_copy_constructible_v<qgkmeans::QGAssigner>);
static_assert(!std::is_copy_assignable_v<qgkmeans::QGAssigner>);
static_assert(std::is_nothrow_move_constructible_v<qgkmeans::QGAssigner>);
static_assert(std::is_nothrow_move_assignable_v<qgkmeans::QGAssigner>);

std::vector<float> gaussian_points(size_t n, size_t d, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> normal;
    std::vector<float> points(n * d);
    for (float& value : points) {
        value = normal(rng);
    }
    return points;
}

struct AssignResult {
    std::vector<PID> ids;
    std::vector<float> distances;
};

template <typename Model>
AssignResult assign_all(const Model& model, const std::vector<float>& queries) {
    const size_t n = queries.size() / model.d;
    AssignResult result{std::vector<PID>(n), std::vector<float>(n)};
    model.assign(n, queries.data(), result.ids.data(), result.distances.data());
    return result;
}

// Every member a copy or move must carry: the parameters, the results, and the
// model state, observed through assign().
template <typename Model>
void expect_same_model(
    const Model& actual,
    const Model& expected,
    const AssignResult& expected_assign,
    const std::vector<float>& queries
) {
    EXPECT_EQ(actual.niter, expected.niter);
    EXPECT_EQ(actual.seed, expected.seed);
    EXPECT_EQ(actual.num_threads, expected.num_threads);
    EXPECT_EQ(actual.final_assignment, expected.final_assignment);
    EXPECT_EQ(actual.verbose, expected.verbose);
    if constexpr (std::is_same_v<Model, qgemeans::QGEMeans>) {
        EXPECT_EQ(actual.batch_size, expected.batch_size);
        EXPECT_EQ(actual.ef_search, expected.ef_search);
    } else {
        EXPECT_EQ(actual.spherical, expected.spherical);
        EXPECT_EQ(actual.max_points_per_centroid, expected.max_points_per_centroid);
        EXPECT_EQ(actual.min_points_per_centroid, expected.min_points_per_centroid);
        EXPECT_EQ(actual.early_stop_threshold, expected.early_stop_threshold);
    }
    EXPECT_EQ(actual.d, expected.d);
    EXPECT_EQ(actual.k, expected.k);
    EXPECT_EQ(actual.centroids, expected.centroids);
    EXPECT_EQ(actual.assignments, expected.assignments);
    EXPECT_EQ(actual.distances, expected.distances);
    ASSERT_EQ(actual.iteration_stats.size(), expected.iteration_stats.size());
    for (size_t i = 0; i < actual.iteration_stats.size(); ++i) {
        EXPECT_EQ(
            actual.iteration_stats[i].iteration, expected.iteration_stats[i].iteration
        );
        EXPECT_EQ(actual.iteration_stats[i].obj, expected.iteration_stats[i].obj);
        EXPECT_EQ(actual.iteration_stats[i].shift, expected.iteration_stats[i].shift);
        EXPECT_EQ(actual.iteration_stats[i].nsplit, expected.iteration_stats[i].nsplit);
    }
    EXPECT_EQ(actual.final_obj, expected.final_obj);
    const AssignResult result = assign_all(actual, queries);
    EXPECT_EQ(result.ids, expected_assign.ids);
    EXPECT_EQ(result.distances, expected_assign.distances);
}

// Copies and moves a trained model into new and into differently shaped, trained
// models, and checks every member against the source.
template <typename Model, typename Parameters>
void check_special_members(
    size_t d, size_t k, const Parameters& parameters, size_t other_d, size_t other_k
) {
    const auto data = gaussian_points(20 * k, d, 3);
    const auto queries = gaussian_points(50, d, 4);
    Model source(d, k, parameters);
    source.train(data.size() / d, data.data());
    const AssignResult expected = assign_all(source, queries);

    Parameters other_parameters;
    other_parameters.niter = 1;
    const auto other_data = gaussian_points(20 * other_k, other_d, 5);
    const auto trained_other = [&] {
        Model other(other_d, other_k, other_parameters);
        other.train(other_data.size() / other_d, other_data.data());
        return other;
    };

    {
        SCOPED_TRACE("copy construction");
        const Model copy(source);  // NOLINT(performance-unnecessary-copy-initialization)
        expect_same_model(copy, source, expected, queries);
    }
    {
        SCOPED_TRACE("copy assignment");
        Model target = trained_other();
        target = source;
        expect_same_model(target, source, expected, queries);
        const Model& self = target;
        target = self;
        expect_same_model(target, source, expected, queries);
    }
    {
        // An untrained target has no model state, so assign() would throw had the
        // assignment dropped it.
        SCOPED_TRACE("copy assignment to an untrained model");
        Model target(other_d, other_k, other_parameters);
        target = source;
        expect_same_model(target, source, expected, queries);
    }
    {
        SCOPED_TRACE("move construction");
        Model copy(source);
        const Model moved(std::move(copy));
        expect_same_model(moved, source, expected, queries);
    }
    {
        SCOPED_TRACE("move assignment");
        Model copy(source);
        Model target = trained_other();
        target = std::move(copy);
        expect_same_model(target, source, expected, queries);
    }
    {
        SCOPED_TRACE("move assignment to an untrained model");
        Model copy(source);
        Model target(other_d, other_k, other_parameters);
        target = std::move(copy);
        expect_same_model(target, source, expected, queries);
    }
    // The source is unchanged by being copied.
    expect_same_model(source, source, expected, queries);
}

TEST(KMeansSpecialMembersTest, RaBitQKMeansCopiesAndMovesEveryMember) {
    rabitqkmeans::RaBitQKMeansParameters parameters;
    parameters.niter = 3;
    parameters.seed = 7;
    parameters.num_threads = 2;
    parameters.spherical = true;
    parameters.min_points_per_centroid = 5;
    parameters.early_stop_threshold = 0.5;
    parameters.max_points_per_centroid = 10;
    check_special_members<rabitqkmeans::RaBitQKMeans>(64, 8, parameters, 128, 4);
}

TEST(KMeansSpecialMembersTest, QGKMeansCopiesAndMovesEveryMember) {
    qgkmeans::QGKMeansParameters parameters;
    parameters.niter = 3;
    parameters.seed = 9;
    parameters.num_threads = 2;
    parameters.min_points_per_centroid = 5;
    parameters.early_stop_threshold = 0.5;
    parameters.nbits = 8;
    check_special_members<qgkmeans::QGKMeans>(64, 40, parameters, 128, 36);
}

TEST(KMeansSpecialMembersTest, QGEMeansCopiesAndMovesEveryMember) {
    qgemeans::QGEMeansParameters parameters;
    parameters.niter = 3;
    parameters.seed = 9;
    parameters.num_threads = 2;
    parameters.batch_size = 64;
    parameters.ef_search = 24;
    check_special_members<qgemeans::QGEMeans>(64, 40, parameters, 128, 36);
}

TEST(KMeansSpecialMembersTest, QGAssignerMovesItsGraphAndClearsHintsWhenMovedFrom) {
    constexpr size_t kDim = 64, kClusters = 40, kPoints = 100;
    const auto centroids = gaussian_points(kClusters, kDim, 1);
    const auto x = gaussian_points(kPoints, kDim, 2);
    std::vector<PID> expected_ids(kPoints), ids(kPoints);
    std::vector<float> expected_distances(kPoints), distances(kPoints);
    qgkmeans::QGAssigner source(kDim, kClusters, 32, 64, 32, 1, 2);
    source.assign(
        centroids.data(), x.data(), kPoints, expected_ids.data(), expected_distances.data()
    );
    source.clear_hints();
    qgkmeans::QGAssigner moved(std::move(source));
    source.clear_hints();  // NOLINT(bugprone-use-after-move): allowed after a move
    moved.assign(centroids.data(), x.data(), kPoints, ids.data(), distances.data());
    EXPECT_EQ(ids, expected_ids);
    EXPECT_EQ(distances, expected_distances);
    source = std::move(moved);
    source.clear_hints();
    source.assign(centroids.data(), x.data(), kPoints, ids.data(), distances.data());
    EXPECT_EQ(ids, expected_ids);
    EXPECT_EQ(distances, expected_distances);
}

}  // namespace
}  // namespace rabitqlib
