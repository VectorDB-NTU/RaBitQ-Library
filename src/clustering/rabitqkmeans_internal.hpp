#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "rabitqlib/clustering/rabitqkmeans.hpp"
#include "rabitqlib/core/metric.hpp"
#include "rabitqlib/core/rotator.hpp"
#include "rabitqlib/fastscan/query.hpp"
#include "rabitqlib/index/types.hpp"

namespace rabitqlib::rabitqkmeans::detail {

// Encode immutable training points once; each moving centroid supplies one LUT.
// RaBitQKMeans validates inputs and keeps the borrowed x buffer alive through training.
// Points are encoded around their mean, or around a given d-element center.
class RaBitQAssignment::Worker {
    size_t dim_;
    size_t num_clusters_;
    const float* data_;
    size_t num_points_;
    size_t num_batches_;
    uint32_t num_workers_;
    MetricType metric_type_;
    size_t padded_dim_;
    rotator_impl::FhtBlockRotator rotator_;
    std::vector<float> center_;
    std::vector<char> batch_data_;
    std::vector<BatchQuery<float>> centroid_queries_;
    std::vector<float> rotated_query_;
    std::vector<float> lookup_table_;

   public:
    static void validate_parameters(size_t k, const RaBitQKMeansParameters& cp);

    Worker(
        size_t d,
        size_t k,
        const float* x,
        size_t n,
        uint32_t num_workers,
        const RaBitQKMeansParameters& cp,
        const float* center = nullptr
    );

    void store_model_state(ModelState& state) const;

    [[nodiscard]] static bool has_model_state(const ModelState& state, size_t d);

    // Requires validated inputs and centroids.
    static void assign_with_state(
        size_t d,
        size_t k,
        const float* centroids,
        const float* x,
        size_t n,
        uint32_t num_workers,
        const RaBitQKMeansParameters& cp,
        const ModelState& state,
        PID* assignments,
        float* distances
    );

    void assign(const float* centroids, PID* assignments, float* distances, bool = false);
};

}  // namespace rabitqlib::rabitqkmeans::detail
