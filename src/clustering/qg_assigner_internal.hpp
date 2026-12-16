#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "rabitqlib/clustering/detail/centroid_graph_cache.hpp"
#include "rabitqlib/core/metric.hpp"
#include "rabitqlib/index/types.hpp"

namespace rabitqlib::symqg {
template <typename T>
class QuantizedGraph;
template <>
class QuantizedGraph<float>;
class QGBuilder;
namespace detail {
struct SearchScratch;
}  // namespace detail
}  // namespace rabitqlib::symqg

// The SymphonyQG centroid-graph assigner shared by QGKMeans and QGEMeans, compiled in
// qg_assigner.cpp. qgemeans.cpp includes this header and compiles with
// -ffp-contract=off, so no inline function here may contain a contractible a * b + c.
namespace rabitqlib::clustering::detail {

// Padded dimensions from which assignment caches each query's sum of coordinates.
constexpr size_t kMinQuerySumDim = 512;

// Most centroids one search returns: the nearest, and the second for QGEMeans'
// removal costs.
constexpr uint32_t kMaxQGResults = 2;

// Settings that determine a centroid graph and its search results.
struct QGGraphSettings {
    uint32_t max_degree;
    uint32_t ef_construction;
    uint32_t ef_search;
    uint32_t graph_build_iterations;
    uint32_t num_threads = 0;
    uint32_t seed = 42;
    MetricType metric_type = METRIC_L2;
    // QG's own storage argument, which is 0 for raw float32.
    uint32_t quantization_bits = 0;
    // Centroids each search returns, 1 or 2.
    uint32_t results = 1;

    [[nodiscard]] bool operator==(const QGGraphSettings& other) const;
};

// Checks the centroid-graph settings; component prefixes the error messages.
void validate_graph_parameters(
    const char* component, size_t d, size_t k, const QGGraphSettings& settings
);

// Per-point query sums for repeated searches of the same input vectors. Either
// owns storage for one training call or borrows caller storage. State is
// read-only while workers run.
class QuerySumCache {
    enum class State { Disabled, Pending, Ready };
    State state_ = State::Disabled;
    std::vector<float> storage_;
    float* values_ = nullptr;

   public:
    // Owns storage, allocated by prepare(), when reused and padded_dim is large enough.
    QuerySumCache(size_t padded_dim, bool reused);

    QuerySumCache(float* values, bool ready);

    QuerySumCache(const QuerySumCache&) = delete;
    QuerySumCache& operator=(const QuerySumCache&) = delete;
    ~QuerySumCache();

    // Allocates owned storage for n points. Training keeps n and the
    // input/rotation fixed throughout this lifetime.
    void prepare(size_t n);

    [[nodiscard]] const float* cached(size_t i) const;

    void store(size_t i, float value) const;

    // Commit only after every worker and the caller's state update succeed.
    void complete();
};

/**
 * Builds a SymphonyQG over a fixed number of centroids and finds each vector's
 * nearest centroid, and optionally the second nearest. The graph allocation and
 * per-thread search scratch are reused between calls; assign_with_cache() uses
 * the previous assignment as the next call's search hint.
 */
class QGAssigner {
   public:
    // component prefixes the error messages. Without per-worker scratch, only
    // search_built_graph(), which allocates its own, may search.
    QGAssigner(
        size_t d,
        size_t k,
        const QGGraphSettings& settings,
        const char* component,
        bool per_worker_scratch = true
    );
    QGAssigner(QGAssigner&& other) noexcept;
    QGAssigner& operator=(QGAssigner&& other) noexcept;
    ~QGAssigner();

    [[nodiscard]] size_t padded_dim() const;

    void clear_hints();

    void rebuild_centroid_graph(const float* centroids);

    // Moves the graph's vertices to centroids, keeping its edges. Requires a graph
    // built by rebuild_centroid_graph() and build state that was not released.
    void refresh_centroid_graph(const float* centroids);

    // Frees the graph builder and the per-thread search scratch once the graph is
    // final. Only search_built_graph() may be called afterwards.
    void release_build_state();

    // Rebuilds the graph over centroids and assigns all n points, hinted by the
    // previous call's assignments when it had the same n.
    void assign_with_cache(
        const float* centroids,
        const float* x,
        size_t n,
        PID* assignments,
        float* distances,
        QuerySumCache& query_sums
    );

    // Requires a graph built from centroids. Uses no hints or query-sum cache
    // and allocates its own scratch, so concurrent calls only read the graph.
    void search_built_graph(
        const float* centroids, const float* x, size_t n, PID* assignments, float* distances
    ) const;

    // Searches rows[i] (row i when rows is null) of x for output i with this
    // assigner's scratch; see search_points.
    void search_rows(
        const float* centroids,
        const float* x,
        size_t n,
        const size_t* rows,
        PID* assignments,
        float* distances,
        float* second_distances,
        const QuerySumCache& query_sums
    );

   private:
    friend struct QGAssignerTestAccess;

    /**
     * Searches each point independently for its nearest centroid and distance.
     * Output i reads input row rows[i] (row i when rows is null), which also
     * indexes the query-sum cache. A non-null query_order lists the outputs in
     * scheduling order; non-null hints hold one centroid ID per output. With
     * 2 results and non-null second_distances, also returns the distance to the
     * second nearest (infinity if the search reaches one centroid). centroids
     * may be null for a raw graph; quantized distances are recomputed from it.
     */
    void search_points(
        const float* centroids,
        const float* x,
        size_t n,
        const uint32_t* query_order,
        const size_t* rows,
        const PID* hints,
        PID* assignments,
        float* distances,
        float* second_distances,
        const QuerySumCache& query_sums,
        const std::vector<std::unique_ptr<symqg::detail::SearchScratch>>& scratch
    ) const;

    [[nodiscard]] std::vector<std::unique_ptr<symqg::detail::SearchScratch>>
    make_scratch() const;

    size_t dim_;
    size_t num_clusters_;
    QGGraphSettings settings_;
    uint32_t num_workers_ = 0;
    std::unique_ptr<symqg::QuantizedGraph<float>> graph_;
    std::unique_ptr<symqg::QGBuilder> builder_;
    std::vector<std::unique_ptr<symqg::detail::SearchScratch>> scratch_;
    std::vector<PID> previous_assignments_;
};

// A cached graph: its centroids, the settings it was built with, and an assigner
// that only searches it.
struct CentroidGraphCache::Entry {
    std::vector<float> centroids;
    QGGraphSettings settings;
    QGAssigner assigner;

    Entry(
        size_t d,
        size_t k,
        const float* source,
        const QGGraphSettings& graph,
        const char* component
    )
        : centroids(source, source + k * d)
        , settings(graph)
        , assigner(d, k, graph, component, false) {
        // The builder borrows this copy, so it is freed only after the build.
        assigner.rebuild_centroid_graph(centroids.data());
        assigner.release_build_state();
    }

    [[nodiscard]] bool matches(
        size_t d, size_t k, const float* source, const QGGraphSettings& graph
    ) const {
        return centroids.size() == k * d &&
               std::equal(centroids.begin(), centroids.end(), source) && settings == graph;
    }
};

}  // namespace rabitqlib::clustering::detail
