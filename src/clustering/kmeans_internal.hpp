#pragma once

// Library-private k-means helpers, compiled in kmeans.cpp. qgemeans.cpp includes
// this header and compiles with -ffp-contract=off, so no inline function here may
// contain a contractible a * b + c: that source would emit a differently rounded
// copy of the same inline function, and the linker keeps one copy for every caller.

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "rabitqlib/clustering/detail/kmeans.hpp"  // IWYU pragma: export
#include "rabitqlib/index/types.hpp"

namespace rabitqlib::clustering::detail {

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

[[nodiscard]] bool should_terminate_by_objective(
    double previous_objective, double objective, double early_stop_threshold
);

// Float vectors accumulated in double, in index order.
[[nodiscard]] double l2norm_sqr_f64(const float* vector, size_t d);

// Returns count sorted, distinct row indices in [0, n). The seed sequence keeps
// this stream independent of the centroid initialization stream.
[[nodiscard]] std::vector<size_t> sample_training_points(
    size_t n, size_t count, uint32_t seed
);

// Copy the fields LloydKMeans reads, which every k-means parameter type shares,
// leaving the method-specific ones of `to` unchanged. Keep this list and the
// using-declarations of LloydKMeans the same.
template <typename From, typename To>
void copy_shared_parameters(const From& from, To& to) {
    to.early_stop_threshold = from.early_stop_threshold;
    to.final_assignment = from.final_assignment;
    to.max_points_per_centroid = from.max_points_per_centroid;
    to.min_points_per_centroid = from.min_points_per_centroid;
    to.niter = from.niter;
    to.num_threads = from.num_threads;
    to.seed = from.seed;
    to.spherical = from.spherical;
    to.verbose = from.verbose;
}

}  // namespace rabitqlib::clustering::detail
