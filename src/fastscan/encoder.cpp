#include "rabitqlib/fastscan/encoder.hpp"

#include <array>
#include <cstddef>
#include <stdexcept>
#include <vector>

#include "encoder_internal.hpp"
#include "rabitqlib/core/encoder.hpp"
#include "rabitqlib/core/metric.hpp"
#include "rabitqlib/fastscan/data_layout.hpp"
#include "rabitqlib/fastscan/pack_codes.hpp"

// Serial batch encoders. Parallel = true is in encoder_parallel.cpp.

namespace rabitqlib::quant {

#define RABITQ_FASTSCAN_BATCH_DEFINE(T)                                            \
    template <>                                                                    \
    void quantize_one_batch<T, false>(                                             \
        const T* data,                                                             \
        const T* centroid,                                                         \
        size_t batch_size,                                                         \
        size_t padded_dim,                                                         \
        char* batch_data,                                                          \
        MetricType metric_type                                                     \
    ) {                                                                            \
        detail::quantize_one_batch_impl<T, false>(                                 \
            data, centroid, batch_size, padded_dim, batch_data, metric_type        \
        );                                                                         \
    }                                                                              \
                                                                                   \
    template <>                                                                    \
    void quantize_one_batch<T, false>(                                             \
        const T* data,                                                             \
        size_t batch_size,                                                         \
        size_t padded_dim,                                                         \
        char* batch_data,                                                          \
        MetricType metric_type                                                     \
    ) {                                                                            \
        detail::quantize_one_batch_impl<T, false>(                                 \
            data, batch_size, padded_dim, batch_data, metric_type                  \
        );                                                                         \
    }                                                                              \
                                                                                   \
    template <>                                                                    \
    void quantize_qg_batch<T>(                                                     \
        const T* data,                                                             \
        const T* centroid,                                                         \
        size_t batch_size,                                                         \
        size_t padded_dim,                                                         \
        char* batch_data,                                                          \
        MetricType metric_type                                                     \
    ) {                                                                            \
        if (batch_size > fastscan::kBatchSize) {                                   \
            throw std::invalid_argument(                                           \
                "FastScan single-batch encoding accepts at most 32 vectors"        \
            );                                                                     \
        }                                                                          \
        if (batch_size == 0) {                                                     \
            return;                                                                \
        }                                                                          \
        std::array<T, fastscan::kBatchSize>                                        \
            f_error{}; /* QG batches do not store f_error */                       \
        QGBatchDataMap<T> cur_batch(batch_data, padded_dim);                       \
                                                                                   \
        rabitq_impl::one_bit::one_bit_batch_code<T>(                               \
            data,                                                                  \
            centroid,                                                              \
            batch_size,                                                            \
            padded_dim,                                                            \
            cur_batch.bin_code(),                                                  \
            cur_batch.f_add(),                                                     \
            cur_batch.f_rescale(),                                                 \
            f_error.data(),                                                        \
            metric_type                                                            \
        );                                                                         \
    }                                                                              \
                                                                                   \
    template <>                                                                    \
    void quantize_qg_batch<T>(                                                     \
        const T* data,                                                             \
        size_t batch_size,                                                         \
        size_t padded_dim,                                                         \
        char* batch_data,                                                          \
        MetricType metric_type                                                     \
    ) {                                                                            \
        std::vector<T> centroid(padded_dim, 0);                                    \
        quantize_qg_batch<T>(                                                      \
            data, centroid.data(), batch_size, padded_dim, batch_data, metric_type \
        );                                                                         \
    }
// NOLINTBEGIN(bugprone-macro-parentheses)
RABITQ_FASTSCAN_BATCH_DEFINE(float)
RABITQ_FASTSCAN_BATCH_DEFINE(double)
// NOLINTEND(bugprone-macro-parentheses)
#undef RABITQ_FASTSCAN_BATCH_DEFINE

void quantize_split_batch(
    const float* data,
    const float* centroid,
    size_t batch_size,
    size_t padded_dim,
    size_t ex_bits,
    char* batch_data,
    char* ex_data,
    MetricType metric_type,
    RabitqConfig config
) {
    // Checked here because the sign codes alone only need a multiple of 8.
    if (padded_dim == 0 || padded_dim % 32 != 0) {
        throw std::invalid_argument(
            "quantize_split_batch requires padded_dim to be a positive multiple of 32"
        );
    }
    quantize_one_batch(data, centroid, batch_size, padded_dim, batch_data, metric_type);

    if (ex_bits > 0) {
        for (size_t i = 0; i < batch_size; ++i) {
            quantize_compact_ex_bits(
                data, centroid, padded_dim, ex_bits, ex_data, metric_type, config
            );

            ex_data += ExDataMap<float>::data_bytes(padded_dim, ex_bits);
            data += padded_dim;
        }
    }
}

}  // namespace rabitqlib::quant
