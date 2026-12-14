#include <cstddef>

#include "encoder_internal.hpp"
#include "rabitqlib/core/metric.hpp"
#include "rabitqlib/fastscan/encoder.hpp"

// Batch encoders with Parallel = true. They encode on OpenMP threads when the library is
// built with RABITQ_USE_OPENMP (one_bit_compact_codes keeps the first exception a worker
// throws and rethrows it after the loop) and serially otherwise.

namespace rabitqlib::quant {

#define RABITQ_FASTSCAN_PARALLEL_BATCH_DEFINE(T)                            \
    template <>                                                             \
    void quantize_one_batch<T, true>(                                       \
        const T* data,                                                      \
        const T* centroid,                                                  \
        size_t batch_size,                                                  \
        size_t padded_dim,                                                  \
        char* batch_data,                                                   \
        MetricType metric_type                                              \
    ) {                                                                     \
        detail::quantize_one_batch_impl<T, true>(                           \
            data, centroid, batch_size, padded_dim, batch_data, metric_type \
        );                                                                  \
    }                                                                       \
                                                                            \
    template <>                                                             \
    void quantize_one_batch<T, true>(                                       \
        const T* data,                                                      \
        size_t batch_size,                                                  \
        size_t padded_dim,                                                  \
        char* batch_data,                                                   \
        MetricType metric_type                                              \
    ) {                                                                     \
        detail::quantize_one_batch_impl<T, true>(                           \
            data, batch_size, padded_dim, batch_data, metric_type           \
        );                                                                  \
    }
RABITQ_FASTSCAN_PARALLEL_BATCH_DEFINE(float)
RABITQ_FASTSCAN_PARALLEL_BATCH_DEFINE(double)
#undef RABITQ_FASTSCAN_PARALLEL_BATCH_DEFINE

}  // namespace rabitqlib::quant
