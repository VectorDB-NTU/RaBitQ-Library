#pragma once

#include "rabitqlib/core/metric.hpp"

namespace rabitqlib::index_detail {

// The metric of an index. Callers see L2, IP or cosine; the kernels compute only L2 and IP,
// and the cosine metric runs the IP kernels over unit vectors, so 1 - dot is 1 - cos. The
// value converts to neither implicitly, so every use says which one it needs.
class StoredMetric {
   public:
    StoredMetric() = default;
    explicit StoredMetric(MetricType metric)
        : kernel_(metric == METRIC_COSINE ? METRIC_IP : metric)
        , cosine_(metric == METRIC_COSINE) {}

    // A kernel metric as files before format 2 store it, which have no cosine metric. The
    // value is kept as read, so that readers reject an invalid one by its kernel().
    [[nodiscard]] static StoredMetric from_kernel(MetricType kernel) {
        StoredMetric stored;
        stored.kernel_ = kernel;
        return stored;
    }

    // The metric as the caller gave it.
    [[nodiscard]] MetricType metric() const { return cosine_ ? METRIC_COSINE : kernel_; }
    // The metric the kernels compute: IP for cosine.
    [[nodiscard]] MetricType kernel() const { return kernel_; }
    // Cosine normalizes data, queries and given centroids.
    [[nodiscard]] bool cosine() const { return cosine_; }

   private:
    MetricType kernel_ = METRIC_L2;
    bool cosine_ = false;
};

}  // namespace rabitqlib::index_detail
