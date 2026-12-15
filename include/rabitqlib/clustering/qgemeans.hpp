#pragma once

#include <cstddef>
#include <cstdint>

#include "rabitqlib/clustering/detail/centroid_graph_cache.hpp"
#include "rabitqlib/clustering/detail/emeans.hpp"
#include "rabitqlib/clustering/detail/kmeans.hpp"  // IWYU pragma: export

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

// EMeans policy of QGEMeans: a raw-vector SymphonyQG over the current centroids,
// rebuilt or refreshed before every mini-batch. The Worker is compiled in src/clustering.
struct QGEAssignment {
    static constexpr const char* kName = "QGEMeans";

    // Kept by the model after training for stateless assignment.
    struct ModelState {
        bool trained = false;
        clustering::detail::CentroidGraphCache graph;
    };

    class Worker;
};

extern template class EMeans<QGEMeansParameters, QGEAssignment>;

}  // namespace detail

/**
 * Mini-batch e-means with SymphonyQG graph assignment. Each mini-batch is assigned
 * through a raw-vector graph over the current centroids, rebuilt before every
 * batch or, with max_rebuild_gap above 1, rebuilt less often late in the run and
 * otherwise moved to the current centroids; centroids follow the e-means
 * mass-weighted update and cost-based revival of cheap centroids. train() then
 * assigns every vector to the final centroids.
 */
class QGEMeans : public detail::EMeans<QGEMeansParameters, detail::QGEAssignment> {
    using Base = detail::EMeans<QGEMeansParameters, detail::QGEAssignment>;

   public:
    QGEMeans(size_t d, size_t k);
    QGEMeans(size_t d, size_t k, const QGEMeansParameters& cp);
    QGEMeans(const QGEMeans& other);
    QGEMeans(QGEMeans&& other) noexcept;
    QGEMeans& operator=(const QGEMeans& other);
    QGEMeans& operator=(QGEMeans&& other) noexcept;
    ~QGEMeans();
};

}  // namespace rabitqlib::qgemeans
