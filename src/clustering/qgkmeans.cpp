#include "rabitqlib/clustering/qgkmeans.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "lloyd_kmeans_internal.hpp"  // IWYU pragma: keep (explicit instantiation)
#include "qgkmeans_internal.hpp"
#include "rabitqlib/clustering/detail/qg_assigner.hpp"
#include "rabitqlib/core/metric.hpp"
#include "rabitqlib/index/types.hpp"
#include "rabitqlib/utils/openmp.hpp"  // IWYU pragma: keep (configuration macros)
#include "rabitqlib/utils/space.hpp"

namespace rabitqlib::qgkmeans {

namespace detail {

clustering::detail::QGGraphSettings graph_settings(const QGKMeansParameters& cp) {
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

bool reuses_query_sums(const QGKMeansParameters& cp) {
    return cp.niter > 1 || cp.final_assignment != FinalAssignmentMode::Exact;
}

// Retain graph-specific state for one synchronous training call.
class QGAssignment::Worker {
    size_t dim_;
    const float* data_;
    size_t num_points_;
    uint32_t num_workers_;
    MetricType metric_type_;
    bool quantized_;
    clustering::detail::QGAssigner assigner_;
    clustering::detail::QuerySumCache query_sums_;

   public:
    static void validate_parameters(size_t, const QGKMeansParameters& cp);

    Worker(
        size_t d,
        size_t k,
        const float* x,
        size_t n,
        uint32_t num_workers,
        const QGKMeansParameters& cp
    );

    void assign(
        const float* centroids, PID* assignments, float* distances, bool final = false
    );

    void store_model_state(ModelState& state) const;

    [[nodiscard]] static bool has_model_state(const ModelState& state, size_t);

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
    );
};

void QGAssignment::Worker::validate_parameters(size_t, const QGKMeansParameters& cp) {
    if (cp.nbits != 4 && cp.nbits != 8 && cp.nbits != 32) {
        throw std::invalid_argument("QGKMeans nbits must be 4, 8, or 32");
    }
}

QGAssignment::Worker::Worker(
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

void QGAssignment::Worker::assign(
    const float* centroids, PID* assignments, float* distances, bool final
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

void QGAssignment::Worker::store_model_state(ModelState& state) const {
    state.graph.clear();
    state.trained = true;
}

bool QGAssignment::Worker::has_model_state(const ModelState& state, size_t) {
    return state.trained;
}

void QGAssignment::Worker::assign_with_state(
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

// LloydKMeans' noexcept moves move the model state member by member.
static_assert(
    std::is_nothrow_move_constructible_v<QGAssignment::ModelState> &&
    std::is_nothrow_move_assignable_v<QGAssignment::ModelState>
);

}  // namespace detail

QGAssigner::QGAssigner(
    size_t d,
    size_t k,
    uint32_t max_degree,
    uint32_t ef_construction,
    uint32_t ef_search,
    uint32_t graph_build_iterations,
    uint32_t num_threads,
    uint32_t seed,
    MetricType metric_type,
    uint32_t quantization_bits
)
    : assigner_(
          std::make_unique<clustering::detail::QGAssigner>(
              d,
              k,
              clustering::detail::QGGraphSettings{
                  max_degree,
                  ef_construction,
                  ef_search,
                  graph_build_iterations,
                  num_threads,
                  seed,
                  metric_type,
                  quantization_bits},
              "QGKMeans"
          )
      ) {}

QGAssigner::QGAssigner(QGAssigner&& other) noexcept = default;
QGAssigner& QGAssigner::operator=(QGAssigner&& other) noexcept = default;
QGAssigner::~QGAssigner() = default;

void QGAssigner::assign(
    const float* centroids,
    const float* x,
    size_t n,
    PID* assignments,
    float* distances,
    float* query_sums,
    bool sums_ready
) {
    clustering::detail::QuerySumCache cache(query_sums, sums_ready);
    assigner_->assign_with_cache(centroids, x, n, assignments, distances, cache);
}

void QGAssigner::clear_hints() {
    if (assigner_) {
        assigner_->clear_hints();
    }
}

QGKMeans::QGKMeans(size_t d, size_t k) : QGKMeans(d, k, QGKMeansParameters{}) {}

QGKMeans::QGKMeans(size_t d, size_t k, const QGKMeansParameters& cp) : Base(d, k, cp) {
    clustering::detail::validate_graph_parameters(
        detail::QGAssignment::kName, d, k, detail::graph_settings(cp)
    );
}

QGKMeans::QGKMeans(const QGKMeans& other) = default;
QGKMeans::QGKMeans(QGKMeans&& other) noexcept = default;
QGKMeans& QGKMeans::operator=(const QGKMeans& other) = default;
QGKMeans& QGKMeans::operator=(QGKMeans&& other) noexcept = default;
QGKMeans::~QGKMeans() = default;

}  // namespace rabitqlib::qgkmeans

namespace rabitqlib::clustering::detail {
template class LloydKMeans<qgkmeans::QGKMeansParameters, qgkmeans::detail::QGAssignment>;
}  // namespace rabitqlib::clustering::detail
