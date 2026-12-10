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
};

namespace detail {

// EMeans policy of QGEMeans: a raw-vector SymphonyQG over the current centroids,
// rebuilt before every mini-batch. The Worker is compiled in src/clustering.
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
 * batch; centroids follow the e-means mass-weighted update and cost-based revival
 * of cheap centroids. train() then assigns every vector to the final centroids.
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
