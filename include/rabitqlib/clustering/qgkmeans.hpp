#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "rabitqlib/clustering/detail/kmeans.hpp"  // IWYU pragma: export
#include "rabitqlib/clustering/detail/qg_assigner.hpp"
#include "rabitqlib/core/metric.hpp"
#include "rabitqlib/index/types.hpp"
#include "rabitqlib/utils/openmp.hpp"
#include "rabitqlib/utils/space.hpp"

namespace rabitqlib::qgkmeans {

using clustering::FinalAssignmentMode;

struct QGKMeansParameters {
    // Number of clustering iterations.
    size_t niter = 25;
    bool verbose = false;
    // Normalize centroids after each update.
    bool spherical = false;
    uint32_t seed = 42;
    // Warn below this number of training vectors per centroid.
    size_t min_points_per_centroid = 39;
    // Stop when the absolute relative objective (WCSS) change is at most this value.
    double early_stop_threshold = 0.0;
    FinalAssignmentMode final_assignment = FinalAssignmentMode::Approximate;

    // SymphonyQG assignment parameters.
    uint32_t max_degree = 32;
    uint32_t ef_construction = 240;
    uint32_t ef_search = 16;
    // Graph-building passes after PiPNN initialization; the last refines the graph.
    uint32_t graph_build_iterations = 1;
    uint32_t num_threads = 0;
    // Centroid storage in QG: 32 for raw float32, or 4/8-bit RaBitQ.
    uint32_t nbits = 32;
    // When positive, train on a random sample of k * max_points_per_centroid
    // vectors if there are more, then assign all vectors; 0 trains on all vectors.
    size_t max_points_per_centroid = 0;
};

namespace detail {

[[nodiscard]] inline clustering::detail::QGGraphSettings graph_settings(
    const QGKMeansParameters& cp
) {
    return {
        cp.max_degree,
        cp.ef_construction,
        cp.ef_search,
        cp.graph_build_iterations,
        cp.num_threads,
        cp.seed,
        cp.spherical ? METRIC_IP : METRIC_L2,
        // QG's own storage argument, which is 0 for raw float32.
        cp.nbits == 32 ? 0 : cp.nbits};
}

// Whether training searches the same vectors more than once.
[[nodiscard]] inline bool reuses_query_sums(const QGKMeansParameters& cp) {
    return cp.niter > 1 || cp.final_assignment != FinalAssignmentMode::Exact;
}

}  // namespace detail

/**
 * Builds a SymphonyQG over a fixed number of centroids and assigns vectors to
 * them. The graph allocation and per-thread search scratch are reused between
 * calls, and the previous assignment is used as the next call's search hint.
 */
class QGAssigner {
   public:
    QGAssigner(
        size_t d,
        size_t k,
        uint32_t max_degree,
        uint32_t ef_construction,
        uint32_t ef_search,
        uint32_t graph_build_iterations,
        uint32_t num_threads = 0,
        uint32_t seed = 42,
        MetricType metric_type = METRIC_L2,
        uint32_t quantization_bits = 0
    )
        : assigner_(
              d,
              k,
              {max_degree,
               ef_construction,
               ef_search,
               graph_build_iterations,
               num_threads,
               seed,
               metric_type,
               quantization_bits},
              "QGKMeans"
          ) {}

    // Optional n-element cache: fill it on the first call, then reuse it only
    // for the same input vectors and this assigner. A null pointer disables it.
    void assign(
        const float* centroids,
        const float* x,
        size_t n,
        PID* assignments,
        float* distances,
        float* query_sums = nullptr,
        bool sums_ready = false
    ) {
        clustering::detail::QuerySumCache cache(query_sums, sums_ready);
        assigner_.assign_with_cache(centroids, x, n, assignments, distances, cache);
    }

    void clear_hints() { assigner_.clear_hints(); }

   private:
    clustering::detail::QGAssigner assigner_;
};

namespace detail {

// Retain graph-specific state for one synchronous training call.
class QGAssignment {
    size_t dim_;
    const float* data_;
    size_t num_points_;
    uint32_t num_workers_;
    MetricType metric_type_;
    bool quantized_;
    clustering::detail::QGAssigner assigner_;
    clustering::detail::QuerySumCache query_sums_;

   public:
    static constexpr const char* kName = "QGKMeans";

    static void validate_parameters(size_t, const QGKMeansParameters& cp) {
        if (cp.nbits != 4 && cp.nbits != 8 && cp.nbits != 32) {
            throw std::invalid_argument("QGKMeans nbits must be 4, 8, or 32");
        }
    }

    QGAssignment(
        size_t d,
        size_t k,
        const float* x,
        size_t n,
        uint32_t num_workers,
        const QGKMeansParameters& cp
    )
        : dim_(d)
        , data_(x)
        , num_points_(n)
        , num_workers_(num_workers)
        , metric_type_(cp.spherical ? METRIC_IP : METRIC_L2)
        , quantized_(cp.nbits != 32)
        , assigner_(d, k, graph_settings(cp), kName)
        , query_sums_(assigner_.padded_dim(), reuses_query_sums(cp)) {}

    void assign(
        const float* centroids, PID* assignments, float* distances, bool final = false
    ) {
        query_sums_.prepare(num_points_);
        std::vector<PID> previous_assignments;
        if (final && quantized_) {
            previous_assignments.assign(assignments, assignments + num_points_);
        }
        assigner_.assign_with_cache(
            centroids, data_, num_points_, assignments, distances, query_sums_
        );
        if (previous_assignments.empty()) {
            return;
        }

        // Protect the returned assignments without changing exploration during
        // Lloyd iterations: uphill approximate moves can improve final centroids.
        const auto distance_func =
            metric_type_ == METRIC_IP ? dot_product_dis<float> : euclidean_sqr<float>;
#pragma omp parallel for num_threads(num_workers_) schedule(static)
        for (std::ptrdiff_t index = 0; index < static_cast<std::ptrdiff_t>(num_points_);
             ++index) {
            const size_t point = static_cast<size_t>(index);
            const PID previous = previous_assignments[point];
            if (previous == assignments[point]) {
                continue;
            }
            const float distance =
                distance_func(data_ + point * dim_, centroids + previous * dim_, dim_);
            if (distance < distances[point]) {
                assignments[point] = previous;
                distances[point] = distance;
            }
        }
    }

    // Kept by the model after training for stateless assignment.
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
        const QGKMeansParameters& cp,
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

/** K-means with SymphonyQG graph assignment. */
class QGKMeans
    : public clustering::detail::LloydKMeans<QGKMeansParameters, detail::QGAssignment> {
    using Base = clustering::detail::LloydKMeans<QGKMeansParameters, detail::QGAssignment>;

   public:
    QGKMeans(size_t d, size_t k) : QGKMeans(d, k, QGKMeansParameters{}) {}

    // Graph settings are also checked here, not only when train() or assign() builds the
    // graph. Parameters stay live, so those calls still check them with the same errors.
    QGKMeans(size_t d, size_t k, const QGKMeansParameters& cp) : Base(d, k, cp) {
        clustering::detail::validate_graph_parameters(
            detail::QGAssignment::kName, d, k, detail::graph_settings(cp)
        );
    }
};

}  // namespace rabitqlib::qgkmeans
