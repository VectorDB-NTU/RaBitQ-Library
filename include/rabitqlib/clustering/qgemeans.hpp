#pragma once

#include <cstddef>
#include <cstdint>

#include "rabitqlib/clustering/detail/emeans.hpp"
#include "rabitqlib/clustering/detail/kmeans.hpp"  // IWYU pragma: export
#include "rabitqlib/clustering/detail/qg_assigner.hpp"
#include "rabitqlib/core/metric.hpp"
#include "rabitqlib/index/types.hpp"

namespace rabitqlib::qgemeans {

using clustering::FinalAssignmentMode;

struct QGEMeansParameters {
    // Number of clustering iterations, each one pass over the training vectors.
    size_t niter = 8;
    // Vectors per mini-batch; 0 selects the batch-size law.
    size_t batch_size = 0;
    bool verbose = false;
    uint32_t seed = 42;
    FinalAssignmentMode final_assignment = FinalAssignmentMode::Approximate;

    // SymphonyQG assignment parameters, as in QGKMeansParameters.
    uint32_t max_degree = 32;
    uint32_t ef_construction = 240;
    uint32_t ef_search = 16;
    // Graph-building passes after PiPNN initialization; the last refines the graph.
    uint32_t graph_build_iterations = 1;
    uint32_t num_threads = 0;
    // Largest number of mini-batches between centroid-graph rebuilds; 1 rebuilds
    // before every mini-batch. Larger values rebuild before every mini-batch for the
    // first quarter of the run, then let the gap grow linearly to this value; between
    // rebuilds the graph keeps its edges and moves its vertices to the centroids, and
    // a due revival waits for the mini-batch before the next rebuild (or the last one).
    uint32_t max_rebuild_gap = 1;
};

namespace detail {

constexpr const char* kName = "QGEMeans";

// Centroids each search returns: the nearest centroid labels the vector, and the
// second gives the removal cost of cost-based revival.
constexpr uint32_t kSearchResults = 2;

[[nodiscard]] inline clustering::detail::QGGraphSettings graph_settings(
    const QGEMeansParameters& cp
) {
    return {
        cp.max_degree,
        cp.ef_construction,
        cp.ef_search,
        cp.graph_build_iterations,
        cp.num_threads,
        cp.seed,
        METRIC_L2,
        0,
        kSearchResults};
}

// SymphonyQG assignment for EMeans: a raw-vector graph over the current centroids,
// rebuilt by every prepare(), moved to them with its edges kept by every refresh(),
// and searched for each row's two nearest centroids,
// without hints. The query-sum cache is filled during the first pass, which visits
// every row once, and reused afterwards. assign() searches a cached graph over
// the final centroids.
class QGEAssignment {
    const float* data_;
    const float* centroids_ = nullptr;
    clustering::detail::QGAssigner assigner_;
    clustering::detail::QuerySumCache query_sums_;

   public:
    static constexpr const char* kName = detail::kName;

    static void validate_parameters(size_t d, size_t k, const QGEMeansParameters& cp) {
        clustering::detail::validate_graph_parameters(kName, d, k, graph_settings(cp));
    }

    QGEAssignment(
        size_t d, size_t k, const float* x, size_t n, uint32_t, const QGEMeansParameters& cp
    )
        : data_(x)
        , assigner_(d, k, graph_settings(cp), kName)
        // Later passes and the final approximate assignment reread every row.
        , query_sums_(
              assigner_.padded_dim(),
              cp.niter > 1 || cp.final_assignment != FinalAssignmentMode::Exact
          ) {
        query_sums_.prepare(n);
    }

    void prepare(const float* centroids) {
        centroids_ = centroids;
        assigner_.rebuild_centroid_graph(centroids);
    }

    void refresh(const float* centroids) {
        centroids_ = centroids;
        assigner_.refresh_centroid_graph(centroids);
    }

    void assign_batch(
        const size_t* rows,
        size_t count,
        PID* assignments,
        float* distances,
        float* second_distances
    ) {
        assigner_.search_rows(
            centroids_,
            data_,
            count,
            rows,
            assignments,
            distances,
            second_distances,
            query_sums_
        );
    }

    // Every row has been searched once, so its query sum is cached.
    void end_pass() { query_sums_.complete(); }

    struct ModelState {
        bool trained = false;
        clustering::detail::CentroidGraphCache graph;
    };

    void store_model_state(ModelState& state) const {
        state.graph.clear();
        state.trained = true;
    }

    [[nodiscard]] static bool has_model_state(const ModelState& state, size_t) {
        return state.trained;
    }

    // Requires validated inputs and centroids. Reuses the cached centroid graph.
    static void assign_with_state(
        size_t d,
        size_t k,
        const float* centroids,
        const float* x,
        size_t n,
        uint32_t,
        const QGEMeansParameters& cp,
        const ModelState& state,
        PID* assignments,
        float* distances
    ) {
        state.graph.assign(
            d, k, centroids, graph_settings(cp), kName, x, n, assignments, distances
        );
    }
};

}  // namespace detail

/**
 * Mini-batch e-means with SymphonyQG graph assignment. Each mini-batch is assigned
 * through a raw-vector graph over the current centroids, rebuilt before every
 * batch or, with max_rebuild_gap above 1, rebuilt less often late in the run and
 * otherwise moved to the current centroids; centroids follow the e-means mass-weighted
 * update and cost-based revival of cheap centroids. train() then assigns every vector to
 * the final centroids.
 */
class QGEMeans : public detail::EMeans<QGEMeansParameters, detail::QGEAssignment> {
    using Base = detail::EMeans<QGEMeansParameters, detail::QGEAssignment>;

   public:
    QGEMeans(size_t d, size_t k) : QGEMeans(d, k, QGEMeansParameters{}) {}

    QGEMeans(size_t d, size_t k, const QGEMeansParameters& cp) : Base(d, k, cp) {}
};

}  // namespace rabitqlib::qgemeans
