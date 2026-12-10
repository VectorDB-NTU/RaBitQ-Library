#pragma once

// Library-private k-means helpers, compiled in kmeans.cpp. Keep inline functions
// with floating-point arithmetic out of this header: a source compiled with other
// floating-point flags would emit a differently rounded copy of the same inline
// function, and the linker keeps one copy for every caller.

#include <cstddef>
#include <cstdint>
#include <vector>

#include "rabitqlib/clustering/detail/kmeans.hpp"  // IWYU pragma: export

namespace rabitqlib::clustering::detail {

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
