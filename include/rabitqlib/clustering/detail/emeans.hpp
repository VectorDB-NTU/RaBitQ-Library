#pragma once

// The mini-batch e-means algorithm QGEMeans trains with, independent of how each
// mini-batch is assigned: Algorithm 1 of arXiv 2611.09501, with the constants of
// the FAISS reference implementation (faiss/contrib/e_means at b14b3d693, MIT
// license): the throughput batch-size law (d > 16), the step law, a cosine
// schedule and cost-based revival. EMeans runs it over a pluggable assignment, as
// LloydKMeans does for Lloyd's algorithm.

#include <cstddef>
#include <cstdint>
#include <vector>

#include "rabitqlib/clustering/detail/kmeans.hpp"
#include "rabitqlib/index/types.hpp"

namespace rabitqlib::qgemeans::detail {

/**
 * Mini-batch e-means over an assignment policy, the counterpart of LloydKMeans. Its
 * members are compiled in src/clustering/qgemeans.cpp and explicitly instantiated
 * there for QGEMeans only. Parameters provides niter, batch_size, verbose, seed,
 * final_assignment, num_threads and max_rebuild_gap. The policy is a complete
 * type providing
 *
 *   static constexpr const char* kName;  // prefixes messages and output
 *   struct ModelState;  // kept by the model for assign(), nothrow movable
 *   class Worker;       // one training call, defined with the library sources
 */
template <typename Parameters, typename Assignment>
class EMeans : public Parameters {
   public:
    using Parameters::batch_size;
    using Parameters::final_assignment;
    using Parameters::max_rebuild_gap;
    using Parameters::niter;
    using Parameters::num_threads;
    using Parameters::seed;
    using Parameters::verbose;

    EMeans(size_t d, size_t k, const Parameters& cp);
    EMeans(const EMeans& other);
    EMeans(EMeans&& other) noexcept;
    // Strong guarantee: a failed copy leaves this model unchanged.
    EMeans& operator=(const EMeans& other);
    EMeans& operator=(EMeans&& other) noexcept;
    ~EMeans();

    void train(size_t n, const float* x);

    /**
     * Trains the same centroids as train() but skips its final assignment of all n
     * vectors. Leaves assignments and distances empty and final_obj zero;
     * centroids, iteration_stats and assign() match a train() call.
     */
    void train_centroids(size_t n, const float* x);

    /**
     * Assigns n row-major vectors to the current centroids with final_assignment.
     * Each vector's result is independent of the others in the call. Requires a
     * successful train() or train_centroids(); the outputs hold n elements each
     * and must not overlap x or centroids.
     */
    void assign(
        size_t n, const float* x, PID* point_assignments, float* point_distances
    ) const;

    size_t d;
    size_t k;
    std::vector<float> centroids;
    std::vector<PID> assignments;
    std::vector<float> distances;
    // One entry per iteration: obj sums the mini-batch assignment distances of that
    // iteration, shift is the squared centroid displacement over it, and nsplit counts
    // revived centroids.
    std::vector<clustering::KMeansIterationStats> iteration_stats;
    // Objective of the final returned assignments against the final centroids.
    double final_obj = 0.0;

   private:
    void fit(size_t n, const float* x, bool assign_all);
    void assign_points(
        size_t n,
        const float* x,
        uint32_t num_workers,
        PID* point_assignments,
        float* point_distances
    ) const;
    void validate_parameters() const;
    [[nodiscard]] uint32_t resolved_num_workers() const;

    // Kept for assign(); empty until the first successful fit.
    typename Assignment::ModelState model_state_;
};

}  // namespace rabitqlib::qgemeans::detail
