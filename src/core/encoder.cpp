#include "rabitqlib/core/encoder.hpp"

#include <cstddef>
#include <cstdint>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <vector>

#include "fast_scale_table.hpp"
#include "rabitqlib/core/data_layout.hpp"
#include "rabitqlib/core/detail/eigen.hpp"
#include "rabitqlib/core/detail/rabitq_impl.hpp"
#include "rabitqlib/core/metric.hpp"
#include "rabitqlib/core/types.hpp"
#include "rabitqlib/utils/space.hpp"

namespace rabitqlib::quant {

// Before 0.10 these bodies were inline in core/encoder.hpp; they are unchanged.

RabitqConfig faster_config(size_t dim, size_t total_bits) {
    RabitqConfig config;
    if (total_bits > 1) {
        const size_t ex_bits = total_bits - 1;
        const std::optional<double> frozen =
            rabitq_impl::ex_bits::frozen_const_scaling_factor(dim, ex_bits);
        config.t_const = frozen.has_value()
                             ? *frozen
                             : rabitq_impl::ex_bits::const_scaling_factor(dim, ex_bits);
    }
    return config;
}

// Before 0.10 the encoder templates below were inline in core/encoder.hpp; each
// specialization keeps that body. The lists match the header.
// clang-format off
#define RABITQ_ENCODER_DATA_TYPES(X) X(float) X(double)
#define RABITQ_ENCODER_CODE_TYPES(X) \
    X(float, uint8_t)                \
    X(float, uint16_t)               \
    X(float, uint32_t)               \
    X(float, int)                    \
    X(double, uint8_t)               \
    X(double, uint16_t)              \
    X(double, uint32_t)              \
    X(double, int)
#define RABITQ_ENCODER_WORD_TYPES(X) \
    X(float, uint8_t)                \
    X(float, uint16_t)               \
    X(float, uint32_t)               \
    X(float, uint64_t)               \
    X(double, uint8_t)               \
    X(double, uint16_t)              \
    X(double, uint32_t)              \
    X(double, uint64_t)
// clang-format on

// NOLINTBEGIN(bugprone-macro-parentheses)
#define RABITQ_ENCODER_DEFINE(T)                                          \
    template <>                                                           \
    void quantize_compact_one_bit<T>(                                     \
        const T* data,                                                    \
        const T* centroid,                                                \
        size_t padded_dim,                                                \
        char* bin_data,                                                   \
        MetricType metric_type                                            \
    ) {                                                                   \
        BinDataMap<T> cur_bin_data(bin_data, padded_dim);                 \
        T f_add;                                                          \
        T f_rescale;                                                      \
        T f_error;                                                        \
                                                                          \
        rabitq_impl::one_bit::one_bit_compact_code_to_bytes<T, uint64_t>( \
            data,                                                         \
            centroid,                                                     \
            padded_dim,                                                   \
            cur_bin_data.bin_code(),                                      \
            f_add,                                                        \
            f_rescale,                                                    \
            f_error,                                                      \
            metric_type                                                   \
        );                                                                \
        cur_bin_data.f_add() = f_add;                                     \
        cur_bin_data.f_rescale() = f_rescale;                             \
        cur_bin_data.f_error() = f_error;                                 \
    }                                                                     \
                                                                          \
    template <>                                                           \
    void quantize_compact_ex_bits<T>(                                     \
        const T* data,                                                    \
        const T* centroid,                                                \
        size_t padded_dim,                                                \
        size_t ex_bits,                                                   \
        char* ex_data,                                                    \
        MetricType metric_type,                                           \
        RabitqConfig config                                               \
    ) {                                                                   \
        ExDataMap<T> cur_ex_data(ex_data, padded_dim, ex_bits);           \
                                                                          \
        /* The ex-code error factor is not stored. */                     \
        T f_add_ex;                                                       \
        T f_rescale_ex;                                                   \
        T f_error_ex;                                                     \
                                                                          \
        rabitq_impl::ex_bits::ex_bits_compact_code(                       \
            data,                                                         \
            centroid,                                                     \
            padded_dim,                                                   \
            ex_bits,                                                      \
            cur_ex_data.ex_code(),                                        \
            f_add_ex,                                                     \
            f_rescale_ex,                                                 \
            f_error_ex,                                                   \
            metric_type,                                                  \
            config.t_const                                                \
        );                                                                \
        cur_ex_data.f_add_ex() = f_add_ex;                                \
        cur_ex_data.f_rescale_ex() = f_rescale_ex;                        \
    }
RABITQ_ENCODER_DATA_TYPES(RABITQ_ENCODER_DEFINE)
#undef RABITQ_ENCODER_DEFINE

#define RABITQ_ENCODER_DEFINE(T, TP)                \
    template <>                                     \
    void quantize_compact_one_bit<T, TP*>(          \
        const T* data,                              \
        const T* centroid,                          \
        size_t padded_dim,                          \
        TP* compact_code,                           \
        T& f_add,                                   \
        T& f_rescale,                               \
        T& f_error,                                 \
        MetricType metric_type                      \
    ) {                                             \
        rabitq_impl::one_bit::one_bit_compact_code( \
            data,                                   \
            centroid,                               \
            padded_dim,                             \
            compact_code,                           \
            f_add,                                  \
            f_rescale,                              \
            f_error,                                \
            metric_type                             \
        );                                          \
    }                                               \
                                                    \
    template <>                                     \
    void quantize_compact_one_bit<T, TP*>(          \
        const T* data,                              \
        size_t padded_dim,                          \
        TP* compact_code,                           \
        T& f_add,                                   \
        T& f_rescale,                               \
        T& f_error,                                 \
        MetricType metric_type                      \
    ) {                                             \
        std::vector<T> centroid(padded_dim, 0);     \
        rabitq_impl::one_bit::one_bit_compact_code( \
            data,                                   \
            centroid.data(),                        \
            padded_dim,                             \
            compact_code,                           \
            f_add,                                  \
            f_rescale,                              \
            f_error,                                \
            metric_type                             \
        );                                          \
    }
RABITQ_ENCODER_WORD_TYPES(RABITQ_ENCODER_DEFINE)
#undef RABITQ_ENCODER_DEFINE

#define RABITQ_ENCODER_DEFINE(T, TP)                                                     \
    template <>                                                                          \
    void quantize_full_single<T, TP>(                                                    \
        const T* data,                                                                   \
        size_t dim,                                                                      \
        size_t total_bits,                                                               \
        TP* total_code,                                                                  \
        T& f_add,                                                                        \
        T& f_rescale,                                                                    \
        T& f_error,                                                                      \
        MetricType metric_type,                                                          \
        RabitqConfig config                                                              \
    ) {                                                                                  \
        std::vector<T> centroid(dim, 0);                                                 \
        rabitq_impl::total_bits::rabitq_full_impl<T, TP>(                                \
            data,                                                                        \
            centroid.data(),                                                             \
            dim,                                                                         \
            total_bits,                                                                  \
            total_code,                                                                  \
            f_add,                                                                       \
            f_rescale,                                                                   \
            f_error,                                                                     \
            metric_type,                                                                 \
            config.t_const                                                               \
        );                                                                               \
    }                                                                                    \
                                                                                         \
    template <>                                                                          \
    void quantize_full_single<T, TP>(                                                    \
        const T* data,                                                                   \
        const T* centroid,                                                               \
        size_t dim,                                                                      \
        size_t total_bits,                                                               \
        TP* total_code,                                                                  \
        T& f_add,                                                                        \
        T& f_rescale,                                                                    \
        T& f_error,                                                                      \
        MetricType metric_type,                                                          \
        RabitqConfig config                                                              \
    ) {                                                                                  \
        rabitq_impl::total_bits::rabitq_full_impl<T, TP>(                                \
            data,                                                                        \
            centroid,                                                                    \
            dim,                                                                         \
            total_bits,                                                                  \
            total_code,                                                                  \
            f_add,                                                                       \
            f_rescale,                                                                   \
            f_error,                                                                     \
            metric_type,                                                                 \
            config.t_const                                                               \
        );                                                                               \
    }                                                                                    \
                                                                                         \
    template <>                                                                          \
    void quantize_scalar<T, TP>(                                                         \
        const T* data,                                                                   \
        size_t dim,                                                                      \
        size_t total_bits,                                                               \
        TP* total_code,                                                                  \
        T& delta,                                                                        \
        T& vl,                                                                           \
        RabitqConfig config,                                                             \
        ScalarQuantizerType scalar_quantizer_type                                        \
    ) {                                                                                  \
        std::vector<T> centroid(dim, 0);                                                 \
        rabitq_impl::total_bits::rabitq_scalar_impl<T, TP>(                              \
            data,                                                                        \
            centroid.data(),                                                             \
            dim,                                                                         \
            total_bits,                                                                  \
            total_code,                                                                  \
            delta,                                                                       \
            vl,                                                                          \
            config.t_const,                                                              \
            scalar_quantizer_type                                                        \
        );                                                                               \
    }                                                                                    \
                                                                                         \
    template <>                                                                          \
    void quantize_scalar<T, TP>(                                                         \
        const T* data,                                                                   \
        const T* centroid,                                                               \
        size_t dim,                                                                      \
        size_t total_bits,                                                               \
        TP* total_code,                                                                  \
        T& delta,                                                                        \
        T& vl,                                                                           \
        RabitqConfig config                                                              \
    ) {                                                                                  \
        rabitq_impl::total_bits::rabitq_scalar_impl<T, TP>(                              \
            data, centroid, dim, total_bits, total_code, delta, vl, config.t_const       \
        );                                                                               \
    }                                                                                    \
                                                                                         \
    template <>                                                                          \
    void reconstruct_vec<T, TP>(                                                         \
        const TP* quantized_vec, T delta, T vl, size_t dim, T* results                   \
    ) {                                                                                  \
        const auto cols = static_cast<Eigen::Index>(dim);                                \
        RowMajorArrayMap<T> result_arr(results, 1, cols);                                \
        result_arr =                                                                     \
            (ConstRowMajorArrayMap<TP>(quantized_vec, 1, cols).template cast<T>() *      \
             delta) +                                                                    \
            vl;                                                                          \
    }                                                                                    \
                                                                                         \
    template <>                                                                          \
    void reconstruct_full_vec<T, TP>(                                                    \
        const TP* quantized_vec,                                                         \
        const T* centroid,                                                               \
        size_t dim,                                                                      \
        size_t bits,                                                                     \
        T f_rescale,                                                                     \
        T* results,                                                                      \
        MetricType metric_type                                                           \
    ) {                                                                                  \
        const T code_center = -static_cast<T>((static_cast<size_t>(1) << bits) - 1) / 2; \
        const T scale = metric_type == METRIC_L2 ? -f_rescale / 2 : -f_rescale;          \
        const auto cols = static_cast<Eigen::Index>(dim);                                \
        RowMajorArrayMap<T> result_arr(results, 1, cols);                                \
        result_arr =                                                                     \
            ConstRowMajorArrayMap<T>(centroid, 1, cols) +                                \
            scale *                                                                      \
                (ConstRowMajorArrayMap<TP>(quantized_vec, 1, cols).template cast<T>() +  \
                 code_center);                                                           \
    }
RABITQ_ENCODER_CODE_TYPES(RABITQ_ENCODER_DEFINE)
#undef RABITQ_ENCODER_DEFINE
// NOLINTEND(bugprone-macro-parentheses)

#undef RABITQ_ENCODER_WORD_TYPES
#undef RABITQ_ENCODER_CODE_TYPES
#undef RABITQ_ENCODER_DATA_TYPES

void quantize_split_single(
    const float* data,
    const float* centroid,
    size_t padded_dim,
    size_t ex_bits,
    char* bin_data,
    char* ex_data,
    MetricType metric_type,
    RabitqConfig config
) {
    // Checked here because the sign code alone only needs a multiple of 8.
    if (padded_dim == 0 || padded_dim % 32 != 0) {
        throw std::invalid_argument(
            "quantize_split_single requires padded_dim to be a positive multiple of 32"
        );
    }
    quantize_compact_one_bit(data, centroid, padded_dim, bin_data, metric_type);

    if (ex_bits > 0) {
        quantize_compact_ex_bits(
            data, centroid, padded_dim, ex_bits, ex_data, metric_type, config
        );
    }
}

void quantize_xy_single(
    const float* data,
    const float* centroid,
    size_t padded_dim,
    size_t base_bits,
    size_t ex_bits,
    char* base_data,
    char* ex_data,
    MetricType metric_type,
    RabitqConfig config
) {
    rabitq_impl::xy_bits::split_code_with_factor<float>(
        data,
        centroid,
        padded_dim,
        base_bits,
        ex_bits,
        base_data,
        ex_data,
        metric_type,
        config.t_const
    );
}

namespace detail {

QueryCorrections query_corrections(
    const float* query, const float* centroid, size_t dim, MetricType metric
) {
    QueryCorrections corrections{};
    corrections.g_k1xsumq = std::accumulate(query, query + dim, 0.0F) * -0.5F;
    corrections.g_add =
        metric == METRIC_L2
            ? (centroid == nullptr ? l2norm_sqr(query, dim)
                                   : euclidean_sqr(query, centroid, dim))
            : (centroid == nullptr ? 0.0F : -dot_product(query, centroid, dim));
    return corrections;
}

}  // namespace detail
}  // namespace rabitqlib::quant
