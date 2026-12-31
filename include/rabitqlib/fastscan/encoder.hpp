#pragma once

#include <cstddef>

#include "rabitqlib/core/data_layout.hpp"  // IWYU pragma: export (record maps)
#include "rabitqlib/core/detail/unsupported_type.hpp"
#include "rabitqlib/core/encoder.hpp"
#include "rabitqlib/core/metric.hpp"
#include "rabitqlib/fastscan/data_layout.hpp"  // IWYU pragma: export (batch maps)
#include "rabitqlib/fastscan/pack_codes.hpp"   // IWYU pragma: export (kBatchSize)

// The batch encoders below are compiled in the library (src/fastscan/encoder.cpp, and
// src/fastscan/encoder_parallel.cpp for Parallel = true), so that consumer files
// compiled with other ISA flags do not emit their own copies. quantize_one_batch and
// quantize_qg_batch accept float and double data; each accepted combination is an
// explicit specialization, and the primary templates only reject other types.
// quantize_split_batch is a plain function that takes float data only.

namespace rabitqlib::quant {
// Single-batch entry points accept 0..32 rows. Zero rows leave output unchanged.
// Encoding any row throws std::invalid_argument unless padded_dim is a positive multiple
// of 8; scoring needs a multiple of 16.
// Allocate full BatchDataMap/QGBatchDataMap storage even for a partial batch;
// only the first batch_size factors/results are meaningful. Inputs are borrowed for the
// call. Parallel=true encodes on OpenMP threads when the library was built with
// RABITQ_USE_OPENMP; otherwise encoding remains serial.
template <typename T, bool Parallel = false>
void quantize_one_batch(const T*, const T*, size_t, size_t, char*, MetricType = METRIC_L2) {
    static_assert(
        rabitqlib::detail::kUnsupportedType<T>,
        "quantize_one_batch supports only float and double"
    );
}

// Zero centroid.
template <typename T, bool Parallel = false>
void quantize_one_batch(const T*, size_t, size_t, char*, MetricType = METRIC_L2) {
    static_assert(
        rabitqlib::detail::kUnsupportedType<T>,
        "quantize_one_batch supports only float and double"
    );
}

template <typename T>
void quantize_qg_batch(const T*, const T*, size_t, size_t, char*, MetricType = METRIC_L2) {
    static_assert(
        rabitqlib::detail::kUnsupportedType<T>,
        "quantize_qg_batch supports only float and double"
    );
}

// Zero centroid.
template <typename T>
void quantize_qg_batch(const T*, size_t, size_t, char*, MetricType = METRIC_L2) {
    static_assert(
        rabitqlib::detail::kUnsupportedType<T>,
        "quantize_qg_batch supports only float and double"
    );
}

// clang-format off
#define RABITQ_FASTSCAN_BATCH_DECLARE(T)                                                     \
    template <>                                                                             \
    void quantize_one_batch<T, false>(const T*, const T*, size_t, size_t, char*, MetricType); \
    template <>                                                                             \
    void quantize_one_batch<T, true>(const T*, const T*, size_t, size_t, char*, MetricType);  \
    template <>                                                                             \
    void quantize_one_batch<T, false>(const T*, size_t, size_t, char*, MetricType);           \
    template <>                                                                             \
    void quantize_one_batch<T, true>(const T*, size_t, size_t, char*, MetricType);            \
    template <>                                                                             \
    void quantize_qg_batch<T>(const T*, const T*, size_t, size_t, char*, MetricType);         \
    template <>                                                                             \
    void quantize_qg_batch<T>(const T*, size_t, size_t, char*, MetricType);
// clang-format on
RABITQ_FASTSCAN_BATCH_DECLARE(float)
RABITQ_FASTSCAN_BATCH_DECLARE(double)
#undef RABITQ_FASTSCAN_BATCH_DECLARE

// Write the sign codes as quantize_one_batch does and, when ex_bits > 0, one packed
// extra-bit record (ExDataMap<float>) per row to ex_data. Throws std::invalid_argument
// before writing unless padded_dim is a positive multiple of 32, for every ex_bits
// including 0 and for zero rows. quantize_one_batch writes the same bytes as ex_bits = 0.
void quantize_split_batch(
    const float* data,
    const float* centroid,
    size_t batch_size,
    size_t padded_dim,
    size_t ex_bits,
    char* batch_data,
    char* ex_data,
    MetricType metric_type = METRIC_L2,
    RabitqConfig config = RabitqConfig()
);

}  // namespace rabitqlib::quant
