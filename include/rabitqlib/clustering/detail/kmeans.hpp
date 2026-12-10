#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "rabitqlib/clustering/parameters.hpp"  // IWYU pragma: export
#include "rabitqlib/index/types.hpp"

namespace rabitqlib::clustering {

struct KMeansIterationStats {
    size_t iteration = 0;
    double obj = 0;
    double shift = 0;
    size_t nsplit = 0;
};

namespace detail {

// Compiled in src/clustering/kmeans.cpp. Declared here only while the e-means
// implementation, still in emeans.hpp, calls them.

[[nodiscard]] double euclidean_sqr_f64(const float* a, const float* b, size_t d);

// Inputs have already passed clustering validation. GEMM only screens candidates;
// final distances and tie breaking retain the scalar double-precision arithmetic.
// Optional previous assignments contain n valid centroid IDs and may alias the
// output. Recompute their distances against the current, updated centroids.
// Optional centroid_norms holds the squared norm of each of the k centroids,
// accumulated in double in index order, so callers assigning repeatedly to fixed
// centroids compute them once.
void exact_assign(
    const float* x,
    const float* centroids,
    size_t n,
    size_t d,
    size_t k,
    bool spherical,
    uint32_t num_workers,
    PID* assignments,
    float* distances,
    const PID* previous_assignments = nullptr,
    const double* centroid_norms = nullptr
);

// Checks n row-major vectors of d coordinates: n * d must fit in ptrdiff_t, and
// every coordinate must be finite and within the clustering bound. component and
// name prefix the error messages. Requires a non-null x and d > 0.
void validate_points(
    const char* component,
    size_t n,
    size_t d,
    const float* x,
    uint32_t num_workers,
    const char* name
);

// Checks the settings every clustering class shares. iterations is niter,
// named by iterations_name in the error message.
void validate_common_parameters(
    const char* component,
    size_t d,
    size_t k,
    size_t iterations,
    const char* iterations_name,
    uint32_t num_threads,
    FinalAssignmentMode final_assignment
);

// The shared public assign(): checks that a model is trained, with k * d valid
// centroids, and validates the inputs, then calls assign_points() when n > 0.
template <typename AssignPoints>
void assign_trained(
    const char* component,
    bool trained,
    size_t d,
    size_t k,
    const std::vector<float>& centroids,
    size_t n,
    const float* x,
    const PID* point_assignments,
    const float* point_distances,
    uint32_t num_workers,
    AssignPoints&& assign_points
) {
    if (!trained || centroids.size() != k * d) {
        throw std::runtime_error(std::string(component) + " has not been trained");
    }
    validate_points(component, k, d, centroids.data(), num_workers, "centroids");
    if (n == 0) {
        return;
    }
    if (x == nullptr || point_assignments == nullptr || point_distances == nullptr) {
        throw std::invalid_argument(
            std::string(component) + " assign input and output pointers must not be null"
        );
    }
    validate_points(component, n, d, x, num_workers, "x");
    std::forward<AssignPoints>(assign_points)();
}

// Final assignment of n validated points: exhaustive for Exact, approximate()
// otherwise. Requires n > 0 and outputs that do not overlap x or centroids.
template <typename Approximate>
void assign_with_mode(
    FinalAssignmentMode final_assignment,
    const float* x,
    const float* centroids,
    size_t n,
    size_t d,
    size_t k,
    bool spherical,
    uint32_t num_workers,
    PID* point_assignments,
    float* point_distances,
    Approximate&& approximate
) {
    if (final_assignment == FinalAssignmentMode::Exact) {
        exact_assign(
            x,
            centroids,
            n,
            d,
            k,
            spherical,
            num_workers,
            point_assignments,
            point_distances
        );
    } else {
        std::forward<Approximate>(approximate)();
    }
}

/**
 * Lloyd's k-means over an assignment policy. The class serves a closed set of
 * policies: its members are compiled in src/clustering and explicitly instantiated
 * there for RaBitQKMeans and QGKMeans only. A policy is a complete type providing
 *
 *   static constexpr const char* kName;  // prefixes messages and output
 *   struct ModelState;  // kept by the model for assign(), nothrow movable
 *   class Worker;       // one training call, defined with the library sources
 */
template <typename Parameters, typename Assignment>
class LloydKMeans : public Parameters {
   public:
    // Keep in sync with copy_shared_parameters in src/clustering/kmeans_internal.hpp.
    using Parameters::early_stop_threshold;
    using Parameters::final_assignment;
    using Parameters::max_points_per_centroid;
    using Parameters::min_points_per_centroid;
    using Parameters::niter;
    using Parameters::num_threads;
    using Parameters::seed;
    using Parameters::spherical;
    using Parameters::verbose;

    LloydKMeans(size_t d, size_t k, const Parameters& cp);
    LloydKMeans(const LloydKMeans& other);
    LloydKMeans(LloydKMeans&& other) noexcept;
    // Strong guarantee: a failed copy leaves this model unchanged.
    LloydKMeans& operator=(const LloydKMeans& other);
    LloydKMeans& operator=(LloydKMeans&& other) noexcept;
    ~LloydKMeans();

    void train(size_t n, const float* x);

    /**
     * Trains the same centroids as train() but skips its final assignment of all n
     * vectors, which can cost more than every sampled iteration together. Leaves
     * assignments and distances empty and final_obj zero; centroids,
     * iteration_stats and assign() match a train() call.
     */
    void train_centroids(size_t n, const float* x);

    /**
     * Assigns n row-major vectors to the current centroids with final_assignment.
     * Each vector's result is independent of the others in the call and of
     * previous labels. Requires a successful train() or train_centroids(); the
     * outputs hold n elements each and must not overlap x or centroids.
     */
    void assign(
        size_t n, const float* x, PID* point_assignments, float* point_distances
    ) const;

    size_t d;
    size_t k;
    std::vector<float> centroids;
    std::vector<PID> assignments;
    std::vector<float> distances;
    std::vector<KMeansIterationStats> iteration_stats;
    // Objective of the final returned assignments against the final centroids.
    double final_obj = 0.0;

   private:
    // Results of an unfinished fit, committed to the public members at its end.
    struct LloydState;
    struct UpdatePartition;

    // assign_all selects the final assignment that train() returns.
    void fit(size_t n, const float* x, bool assign_all);
    void validate_parameters() const;
    void assign_points(
        size_t n,
        const float* x,
        uint32_t num_workers,
        const float* model_centroids,
        const typename Assignment::ModelState& model_state,
        PID* point_assignments,
        float* point_distances
    ) const;
    void initialize_centroids(const float* x, size_t n, float* out) const;
    void update_centroids(
        const float* x,
        size_t n,
        const std::vector<PID>& training_assignments,
        std::vector<double>& sums,
        std::vector<size_t>& cluster_sizes,
        std::vector<UpdatePartition>& partitions,
        const std::vector<size_t>& worker_for_cluster
    ) const;
    std::pair<size_t, double> consolidate_centroids(
        const float* x,
        size_t n,
        const std::vector<double>& sums,
        std::vector<size_t>& cluster_sizes,
        const std::vector<float>& previous_centroids,
        LloydState& state
    ) const;
    void normalize_centroid(float* centroid) const;
    void normalize_centroids(float* model_centroids) const;
    [[nodiscard]] uint32_t resolved_num_workers() const;

    // Encoding center or centroid graph cache for assign(); see the Assignment type.
    typename Assignment::ModelState assignment_state_;
};

}  // namespace detail

}  // namespace rabitqlib::clustering
