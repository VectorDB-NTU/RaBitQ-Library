#pragma once

#include <cstddef>
#include <cstdint>

#include "rabitqlib/clustering/parameters.hpp"  // IWYU pragma: export
#include "rabitqlib/core/metric.hpp"

namespace rabitqlib {

/**
 * Centroid training parameters for IvfIndex::train, HnswIndex::train and IvfSsdIndex: 10
 * iterations, as in Faiss IVF, on a sample of at most 256 points per centroid, spherical
 * k-means for inner product and cosine, and the given seed. The k-means classes keep
 * their own defaults, which train on all points.
 */
inline rabitqkmeans::RaBitQKMeansParameters default_training_parameters(
    MetricType metric_type, uint32_t seed
) {
    if (metric_type != METRIC_COSINE) {
        validate_metric_type(metric_type);
    }
    rabitqkmeans::RaBitQKMeansParameters cp;
    cp.niter = 10;
    cp.max_points_per_centroid = 256;
    cp.spherical = metric_type != METRIC_L2;
    cp.seed = seed;
    return cp;
}

namespace ivf {
// IvfIndex training (train and the first add) and IvfSsdIndex, for its clusters and IRQ
// inner clusters, use RaBitQKMeans up to this many clusters and QGKMeans above it.
// Tentative: this threshold has not been measured.
inline constexpr size_t kMaxRaBitQKMeansClusters = 2000;
}  // namespace ivf

}  // namespace rabitqlib
