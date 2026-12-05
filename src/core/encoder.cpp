#include "rabitqlib/core/encoder.hpp"

#include <cstddef>
#include <numeric>
#include <optional>

#include "rabitqlib/core/detail/fast_scale_table.hpp"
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
