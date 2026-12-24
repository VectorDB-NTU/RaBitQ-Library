#pragma once

#include <cstddef>
#include <cstdint>

// Training parameters of RaBitQKMeans, which IvfIndex::cp(), HnswIndex::cp() and
// IvfSsdIndex::cp() return.
// Only standard headers: including this does not parse the k-means implementation.
namespace rabitqlib {

namespace clustering {

enum class FinalAssignmentMode : uint8_t {
    Approximate = 0,
    Exact = 1,
};

}  // namespace clustering

namespace rabitqkmeans {

using clustering::FinalAssignmentMode;

struct RaBitQKMeansParameters {
    // Number of clustering iterations.
    size_t niter = 25;
    bool verbose = false;
    // Normalize centroids after each update.
    bool spherical = false;
    uint32_t seed = 42;
    // With verbose, warn below this number of training vectors per centroid.
    size_t min_points_per_centroid = 39;
    // Stop when the absolute relative objective (WCSS) change is at most this value.
    double early_stop_threshold = 0.0;
    FinalAssignmentMode final_assignment = FinalAssignmentMode::Approximate;
    uint32_t num_threads = 0;
    // When positive, train on a random sample of k * max_points_per_centroid
    // vectors if there are more, then assign all vectors; 0 trains on all vectors.
    size_t max_points_per_centroid = 0;
};

}  // namespace rabitqkmeans

}  // namespace rabitqlib
