#pragma once

#include <cstddef>
#include <cstdint>

#include "rabitqlib/clustering/detail/kmeans.hpp"  // IWYU pragma: export
#include "rabitqlib/clustering/detail/qg_assigner.hpp"
#include "rabitqlib/core/metric.hpp"
#include "rabitqlib/index/types.hpp"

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

// LloydKMeans policy of QGKMeans: training searches a SymphonyQG over the current
// centroids. The Worker is compiled in src/clustering.
struct QGAssignment {
    static constexpr const char* kName = "QGKMeans";

    // Kept by the model after training for stateless assignment.
    struct ModelState {
        bool trained = false;
        clustering::detail::CentroidGraphCache graph;
    };

    class Worker;
};

}  // namespace detail

}  // namespace rabitqlib::qgkmeans

namespace rabitqlib::clustering::detail {
extern template class LloydKMeans<
    qgkmeans::QGKMeansParameters,
    qgkmeans::detail::QGAssignment>;
}  // namespace rabitqlib::clustering::detail

namespace rabitqlib::qgkmeans {

/** K-means with SymphonyQG graph assignment. */
class QGKMeans
    : public clustering::detail::LloydKMeans<QGKMeansParameters, detail::QGAssignment> {
    using Base = clustering::detail::LloydKMeans<QGKMeansParameters, detail::QGAssignment>;

   public:
    QGKMeans(size_t d, size_t k);

    // Graph settings are also checked here, not only when train() or assign() builds the
    // graph. Parameters stay live, so those calls still check them with the same errors.
    QGKMeans(size_t d, size_t k, const QGKMeansParameters& cp);
    QGKMeans(const QGKMeans& other);
    QGKMeans(QGKMeans&& other) noexcept;
    QGKMeans& operator=(const QGKMeans& other);
    QGKMeans& operator=(QGKMeans&& other) noexcept;
    ~QGKMeans();
};

}  // namespace rabitqlib::qgkmeans
