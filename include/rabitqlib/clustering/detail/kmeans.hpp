#pragma once

#include <cstddef>
#include <cstdint>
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
