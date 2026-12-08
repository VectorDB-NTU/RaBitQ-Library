#include "rabitqlib/core/query.hpp"

#include <cstddef>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

#include "rabitqlib/core/encoder.hpp"
#include "rabitqlib/core/metric.hpp"
#include "rabitqlib/core/types.hpp"
#include "rabitqlib/utils/space.hpp"
#include "rabitqlib/utils/tools.hpp"

namespace rabitqlib {

// Before 0.10 these members were defined in core/query.hpp; the written bodies are
// unchanged.

// The copy constructor and the moves are the memberwise defaults, written out: MSVC
// does not emit an explicit specialization that is defaulted outside the class, and
// defaulting them in the class would let consumers emit their own copies again.
template <>
SplitSingleQuery<float>::SplitSingleQuery(const SplitSingleQuery& other)
    : rotated_query_(other.rotated_query_)
    , query_bin_(other.query_bin_)
    , G_add_(other.G_add_)
    , G_k1xSumq_(other.G_k1xSumq_)
    , G_kbaseSumq_(other.G_kbaseSumq_)
    , G_kbxSumq_(other.G_kbxSumq_)
    , G_error_(other.G_error_)
    , delta_(other.delta_)
    , vl_(other.vl_)
    , metric_type_(other.metric_type_) {}

template <>
SplitSingleQuery<float>::SplitSingleQuery(SplitSingleQuery&& other) noexcept
    : rotated_query_(other.rotated_query_)
    , query_bin_(std::move(other.query_bin_))
    , G_add_(other.G_add_)
    , G_k1xSumq_(other.G_k1xSumq_)
    , G_kbaseSumq_(other.G_kbaseSumq_)
    , G_kbxSumq_(other.G_kbxSumq_)
    , G_error_(other.G_error_)
    , delta_(other.delta_)
    , vl_(other.vl_)
    , metric_type_(other.metric_type_) {}

template <>
SplitSingleQuery<float>& SplitSingleQuery<float>::operator=(
    SplitSingleQuery&& other
) noexcept {
    rotated_query_ = other.rotated_query_;
    query_bin_ = std::move(other.query_bin_);
    G_add_ = other.G_add_;
    G_k1xSumq_ = other.G_k1xSumq_;
    G_kbaseSumq_ = other.G_kbaseSumq_;
    G_kbxSumq_ = other.G_kbxSumq_;
    G_error_ = other.G_error_;
    delta_ = other.delta_;
    vl_ = other.vl_;
    metric_type_ = other.metric_type_;
    return *this;
}

template <>
SplitSingleQuery<float>& SplitSingleQuery<float>::operator=(const SplitSingleQuery& other) {
    // Copy owned codes before changing their borrowed query and corrections.
    query_bin_ = other.query_bin_;
    rotated_query_ = other.rotated_query_;
    G_add_ = other.G_add_;
    G_k1xSumq_ = other.G_k1xSumq_;
    G_kbaseSumq_ = other.G_kbaseSumq_;
    G_kbxSumq_ = other.G_kbxSumq_;
    G_error_ = other.G_error_;
    delta_ = other.delta_;
    vl_ = other.vl_;
    metric_type_ = other.metric_type_;
    return *this;
}

template <>
SplitSingleQuery<float>::SplitSingleQuery(
    const float* rotated_query,
    size_t padded_dim,
    size_t ex_bits,
    quant::RabitqConfig config,
    MetricType metric_type,
    size_t base_bits
)
    : rotated_query_(rotated_query)
    , query_bin_(div_round_up(padded_dim, 64) * kNumBits, 0) {
    if (base_bits < 1 || base_bits > 8 || ex_bits > 8 || base_bits + ex_bits > 9) {
        throw std::invalid_argument(
            "SplitSingleQuery requires base_bits in [1, 8], ex_bits in [0, 8], "
            "and base_bits + ex_bits <= 9"
        );
    }
    // The query-bit transposition kernels load whole 32-coordinate blocks.
    if (padded_dim == 0 || padded_dim % 32 != 0) {
        throw std::invalid_argument(
            "SplitSingleQuery requires padded_dim to be a positive multiple of 32"
        );
    }

    validate_metric_type(metric_type);

    float c_1 = -static_cast<float>((1 << 1) - 1) / 2.0F;
    float c_base = -static_cast<float>((1U << base_bits) - 1) / 2.0F;
    float c_b = -static_cast<float>((1U << (base_bits + ex_bits)) - 1) / 2.0F;
    float sumq =
        std::accumulate(rotated_query, rotated_query + padded_dim, static_cast<float>(0));

    G_k1xSumq_ = sumq * c_1;
    G_kbaseSumq_ = sumq * c_base;
    G_kbxSumq_ = sumq * c_b;

    metric_type_ = metric_type;

    std::vector<uint8_t> quant_query(padded_dim);
    quant::quantize_scalar<float, uint8_t>(
        rotated_query, padded_dim, kNumBits, quant_query.data(), delta_, vl_, config
    );
    new_transpose_bin_512(quant_query.data(), query_bin_.data(), padded_dim, kNumBits);
}

template <>
void SplitSingleQuery<float>::set_g_add(float residual_norm, float query_centroid_ip) {
    if (metric_type_ == METRIC_L2) {
        G_add_ = residual_norm * residual_norm;
        G_error_ = residual_norm;
    } else if (metric_type_ == METRIC_IP) {
        G_add_ = -query_centroid_ip;
        G_error_ = residual_norm;
    }
}

}  // namespace rabitqlib
