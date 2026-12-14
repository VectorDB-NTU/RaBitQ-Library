#pragma once

// Batch encoding shared by src/fastscan/encoder.cpp and encoder_parallel.cpp. Private:
// the installed fastscan/encoder.hpp declares the compiled entry points.

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "rabitqlib/core/detail/rabitq_impl.hpp"
#include "rabitqlib/core/metric.hpp"
#include "rabitqlib/fastscan/data_layout.hpp"
#include "rabitqlib/fastscan/pack_codes.hpp"

namespace rabitqlib::quant::rabitq_impl::one_bit {
// Encoding requires a positive padded_dim divisible by 8; index pipelines use multiples
// of 32. packed_code needs ceil(num_points / 32) * 32 * (padded_dim / 8) bytes, including
// tail padding.
template <
    typename T,
    bool Parallel = false,
    typename FAdd,
    typename FRescale,
    typename FError>
inline void one_bit_batch_code(
    const T* data,
    const T* centroid,
    size_t num_points,
    size_t padded_dim,
    uint8_t* packed_code,
    FAdd f_add,
    FRescale f_rescale,
    FError f_error,
    MetricType metric_type = METRIC_L2
) {
    std::vector<uint8_t> compact_codes(num_points * padded_dim / 8);

    one_bit_compact_codes<T, uint8_t, Parallel>(
        data,
        centroid,
        num_points,
        padded_dim,
        compact_codes.data(),
        f_add,
        f_rescale,
        f_error,
        metric_type
    );
    fastscan::pack_codes(padded_dim, compact_codes.data(), num_points, packed_code);
}

}  // namespace rabitqlib::quant::rabitq_impl::one_bit

namespace rabitqlib::quant::detail {
template <typename T, bool Parallel>
void quantize_one_batch_impl(
    const T* data,
    const T* centroid,
    size_t batch_size,
    size_t padded_dim,
    char* batch_data,
    MetricType metric_type
) {
    if (batch_size > fastscan::kBatchSize) {
        throw std::invalid_argument(
            "FastScan single-batch encoding accepts at most 32 vectors"
        );
    }
    if (batch_size == 0) {
        return;
    }
    BatchDataMap<T> this_batch(batch_data, padded_dim);

    rabitq_impl::one_bit::one_bit_batch_code<T, Parallel>(
        data,
        centroid,
        batch_size,
        padded_dim,
        this_batch.bin_code(),
        this_batch.f_add(),
        this_batch.f_rescale(),
        this_batch.f_error(),
        metric_type
    );
}

template <typename T, bool Parallel>
void quantize_one_batch_impl(
    const T* data,
    size_t batch_size,
    size_t padded_dim,
    char* batch_data,
    MetricType metric_type
) {
    std::vector<T> centroid(padded_dim, 0);
    quantize_one_batch_impl<T, Parallel>(
        data, centroid.data(), batch_size, padded_dim, batch_data, metric_type
    );
}
}  // namespace rabitqlib::quant::detail
