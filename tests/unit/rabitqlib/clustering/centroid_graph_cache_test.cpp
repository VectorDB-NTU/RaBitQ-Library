#include "rabitqlib/clustering/detail/centroid_graph_cache.hpp"

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <random>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#include "qg_assigner_internal.hpp"  // IWYU pragma: keep (CentroidGraphCache::Entry)
#include "rabitqlib/index/types.hpp"

namespace rabitqlib::clustering::detail {

struct QGAssignerTestAccess {
    static bool holds_build_state(const QGAssigner& assigner) {
        return assigner.builder_ != nullptr || !assigner.scratch_.empty();
    }
};

struct CentroidGraphCacheTestAccess {
    static const void* graph(const CentroidGraphCache& cache) {
        return cache.snapshot().get();
    }
    static bool holds_build_state(const CentroidGraphCache& cache) {
        const auto entry = cache.snapshot();
        return entry != nullptr && QGAssignerTestAccess::holds_build_state(entry->assigner);
    }
};

namespace {

static_assert(std::is_nothrow_default_constructible_v<CentroidGraphCache>);
static_assert(std::is_copy_constructible_v<CentroidGraphCache>);
static_assert(std::is_copy_assignable_v<CentroidGraphCache>);
static_assert(std::is_nothrow_move_constructible_v<CentroidGraphCache>);
static_assert(std::is_nothrow_move_assignable_v<CentroidGraphCache>);

constexpr size_t kDim = 64;
constexpr size_t kClusters = 48;
constexpr size_t kPoints = 200;

std::vector<float> gaussian(size_t n, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> normal;
    std::vector<float> values(n * kDim);
    for (float& value : values) {
        value = normal(rng);
    }
    return values;
}

QGGraphSettings settings() {
    QGGraphSettings graph{32, 64, 32, 1};
    graph.num_threads = 2;
    return graph;
}

struct Result {
    std::vector<PID> ids = std::vector<PID>(kPoints);
    std::vector<float> distances = std::vector<float>(kPoints);
    bool operator==(const Result& other) const {
        return ids == other.ids && distances == other.distances;
    }
};

Result assign(const CentroidGraphCache& cache, const std::vector<float>& centroids) {
    static const auto x = gaussian(kPoints, 7);
    Result result;
    cache.assign(
        kDim,
        kClusters,
        centroids.data(),
        settings(),
        "Test",
        x.data(),
        kPoints,
        result.ids.data(),
        result.distances.data()
    );
    return result;
}

using Access = CentroidGraphCacheTestAccess;

TEST(CentroidGraphCacheTest, CachedGraphKeepsNoBuildState) {
    const auto centroids = gaussian(kClusters, 1);
    CentroidGraphCache cache;
    EXPECT_EQ(Access::graph(cache), nullptr);
    const Result first = assign(cache, centroids);
    ASSERT_NE(Access::graph(cache), nullptr);
    EXPECT_FALSE(Access::holds_build_state(cache));
    // The graph stays searchable after its builder and scratch are gone.
    EXPECT_EQ(assign(cache, centroids), first);
}

TEST(CentroidGraphCacheTest, CopiesShareTheGraphAndRebuildIndependently) {
    const auto centroids = gaussian(kClusters, 1);
    const auto moved_centroids = gaussian(kClusters, 2);
    CentroidGraphCache original;
    const Result expected = assign(original, centroids);
    const void* graph = Access::graph(original);

    CentroidGraphCache copy(original);
    EXPECT_EQ(Access::graph(copy), graph);
    EXPECT_EQ(assign(copy, centroids), expected);
    EXPECT_EQ(Access::graph(copy), graph);

    CentroidGraphCache assigned;
    assigned = original;
    EXPECT_EQ(Access::graph(assigned), graph);

    // New centroids rebuild only that object's graph.
    const Result moved = assign(copy, moved_centroids);
    EXPECT_NE(Access::graph(copy), graph);
    EXPECT_EQ(Access::graph(original), graph);
    EXPECT_EQ(assign(original, centroids), expected);
    EXPECT_EQ(assign(copy, moved_centroids), moved);

    original.clear();
    EXPECT_EQ(Access::graph(original), nullptr);
    EXPECT_EQ(Access::graph(assigned), graph);
}

TEST(CentroidGraphCacheTest, MovesTransferTheGraphAndEmptyTheSource) {
    const auto centroids = gaussian(kClusters, 1);
    CentroidGraphCache source;
    const Result expected = assign(source, centroids);
    const void* graph = Access::graph(source);

    CentroidGraphCache moved(std::move(source));
    EXPECT_EQ(Access::graph(moved), graph);
    EXPECT_EQ(Access::graph(source), nullptr);  // NOLINT(bugprone-use-after-move)

    CentroidGraphCache target;
    assign(target, gaussian(kClusters, 3));
    target = std::move(moved);
    EXPECT_EQ(Access::graph(target), graph);
    EXPECT_EQ(Access::graph(moved), nullptr);  // NOLINT(bugprone-use-after-move)
    EXPECT_EQ(assign(target, centroids), expected);
}

TEST(CentroidGraphCacheTest, ConcurrentAssignOnOneObjectAndOnCopies) {
    const auto centroids = gaussian(kClusters, 1);
    CentroidGraphCache cache;
    const Result expected = assign(cache, centroids);
    const CentroidGraphCache copy(cache);
    CentroidGraphCache fresh;  // builds its graph inside the threads
    std::vector<Result> results(6);
    std::vector<std::thread> threads;
    for (size_t i = 0; i < results.size(); ++i) {
        const CentroidGraphCache* target =
            i % 3 == 0 ? &cache : (i % 3 == 1 ? &copy : &fresh);
        threads.emplace_back([&results, &centroids, i, target] {
            results[i] = assign(*target, centroids);
        });
    }
    for (auto& thread : threads) {
        thread.join();
    }
    for (const Result& result : results) {
        EXPECT_EQ(result, expected);
    }
}

}  // namespace
}  // namespace rabitqlib::clustering::detail
