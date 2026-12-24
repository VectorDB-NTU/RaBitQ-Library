#include "codec.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <type_traits>

#include "../../core/rabitq_impl_internal.hpp"
#include "../../simd/space_backends.hpp"
#include "rabitqlib/core/encoder.hpp"
#include "rabitqlib/core/estimator.hpp"
#include "rabitqlib/fastscan/estimator.hpp"
#include "rabitqlib/utils/packed.hpp"
#include "rabitqlib/utils/space.hpp"

namespace rabitqlib::ivf_ssd::detail {
namespace {
// Refinement needs the full rotated query and correction, plus the additive term
// of the probe that found the point.
struct RefineQuery {
    const float* query;
    float add;
    float correction;

    [[nodiscard]] const float* rotated_query() const { return query; }
    [[nodiscard]] float g_add() const { return add; }
    [[nodiscard]] float g_kbxsumq() const { return correction; }
};
}  // namespace

PrefixFactors split_code(
    const float* rotated_point,
    const float* rotated_center,
    size_t padded_dim,
    size_t mem_dim,
    MetricType metric,
    int* bits,
    float* residual,
    float* centered
) {
    for (size_t i = 0; i < padded_dim; ++i) {
        const float value = rotated_point[i] - rotated_center[i];
        residual[i] = value;
        bits[i] = static_cast<int>(value > 0);
        centered[i] = value > 0 ? 0.5F : -0.5F;
    }

    const float l2_sqr = l2norm_sqr<float>(residual, padded_dim);
    const float l2_norm = std::sqrt(l2_sqr);
    float ip_resi_xucb = dot_product<float>(residual, centered, padded_dim);
    // The code's product with the center is taken over the in-memory dimensions only.
    const float partial_ip_cent_xucb =
        dot_product<float>(rotated_center, centered, mem_dim);
    // Only a zero residual has a zero product with its own code.
    if (ip_resi_xucb == 0) {
        ip_resi_xucb = std::numeric_limits<float>::infinity();
    }
    const float tmp_error = l2_norm * quant::rabitq_impl::kConstEpsilon;
    const auto full = static_cast<float>(padded_dim);
    const auto prefix = static_cast<float>(mem_dim);
    // std::sqrt of an integer is a double; the quotient is rounded to float once.
    const double sqrt_prefix = std::sqrt(static_cast<double>(mem_dim));

    PrefixFactors factors;
    if (metric == METRIC_L2) {
        factors.add =
            l2_sqr + (2 * l2_sqr * partial_ip_cent_xucb / ip_resi_xucb * full / prefix);
        factors.rescale = -2 * l2_sqr / ip_resi_xucb * full / prefix;
        factors.error = static_cast<float>(2 * tmp_error / sqrt_prefix);
    } else {
        factors.add = 1 - dot_product<float>(residual, rotated_center, padded_dim) +
                      (l2_sqr * partial_ip_cent_xucb / ip_resi_xucb * full / prefix);
        factors.rescale = -l2_sqr / ip_resi_xucb * full / prefix;
        factors.error = static_cast<float>(1 * tmp_error / sqrt_prefix);
    }
    return factors;
}

KeptRecord::KeptRecord(const Layout& layout)
    : prefix_bytes_(layout.mem_dim / 8)
    , payload_bytes_(
          layout.raw() ? layout.dim * layout.raw_element_bytes() : layout.record_bytes
      ) {}

uint32_t KeptRecord::cluster_id(const char* record) {
    return rabitqlib::detail::load_packed_value<uint32_t>(record + kClusterIdOffset);
}

uint64_t KeptRecord::id(const char* record) {
    return rabitqlib::detail::load_packed_value<uint64_t>(record + kIdOffset);
}

double KeptRecord::order_key(const char* record) {
    return rabitqlib::detail::load_packed_value<double>(record + kOrderKeyOffset);
}

PrefixFactors KeptRecord::factors(const char* record) const {
    const char* factors = record + factors_offset();
    PrefixFactors result;
    result.add = rabitqlib::detail::load_packed_value<float>(factors);
    result.rescale = rabitqlib::detail::load_packed_value<float>(factors + sizeof(float));
    result.error = rabitqlib::detail::load_packed_value<float>(factors + 2 * sizeof(float));
    return result;
}

template <class T>
double order_key(const T* point, const float* center, size_t dim, MetricType metric) {
    double key = 0.0;
    if (metric == METRIC_IP) {
        for (size_t d = 0; d < dim; ++d) {
            key -= static_cast<double>(point[d]) * static_cast<double>(center[d]);
        }
    } else {
        for (size_t d = 0; d < dim; ++d) {
            const double difference =
                static_cast<double>(point[d]) - static_cast<double>(center[d]);
            key += difference * difference;
        }
    }
    return key;
}

template double order_key<float>(const float*, const float*, size_t, MetricType);
template double order_key<uint8_t>(const uint8_t*, const float*, size_t, MetricType);

bool member_precedes(
    double first_key, uint64_t first_id, double second_key, uint64_t second_id
) {
    if (first_key < second_key) {
        return true;
    }
    if (first_key > second_key) {
        return false;
    }
    return first_id < second_id;
}

PointEncoder::PointEncoder(
    const Layout& layout, MetricType metric, const quant::RabitqConfig& config
)
    : layout_(layout)
    , metric_(metric)
    , config_(config)
    , record_(layout)
    , bits_(layout.padded_dim)
    , residual_(layout.padded_dim)
    , centered_(layout.padded_dim) {}

template <class T>
void PointEncoder::encode(
    const T* point,
    const float* rotated_point,
    const float* center,
    const float* rotated_center,
    uint32_t cluster_id,
    uint64_t id,
    char* record
) {
    const PrefixFactors factors = split_code(
        rotated_point,
        rotated_center,
        layout_.padded_dim,
        layout_.mem_dim,
        metric_,
        bits_.data(),
        residual_.data(),
        centered_.data()
    );
    // Kept records are unaligned byte layouts.
    rabitqlib::detail::PackedValueRef<uint32_t>{record + KeptRecord::kClusterIdOffset} =
        cluster_id;
    rabitqlib::detail::PackedValueRef<uint64_t>{record + KeptRecord::kIdOffset} = id;
    rabitqlib::detail::PackedValueRef<double>{record + KeptRecord::kOrderKeyOffset} =
        order_key(point, center, layout_.dim, metric_);
    pack_binary_to_bytes<uint8_t>(
        bits_.data(),
        reinterpret_cast<uint8_t*>(record + KeptRecord::kPrefixOffset),
        layout_.mem_dim
    );
    char* factor_out = record + record_.factors_offset();
    rabitqlib::detail::PackedValueRef<float>{factor_out} = factors.add;
    rabitqlib::detail::PackedValueRef<float>{factor_out + sizeof(float)} = factors.rescale;
    rabitqlib::detail::PackedValueRef<float>{factor_out + 2 * sizeof(float)} =
        factors.error;

    char* payload = record + record_.payload_offset();
    if (layout_.raw()) {
        assert((std::is_same_v<T, uint8_t> == (*layout_.raw_type == RawType::Uint8)));
        std::memcpy(payload, point, record_.payload_bytes());
        return;
    }
    if (layout_.ssd_dim != 0) {
        pack_binary_to_bytes<uint64_t>(
            bits_.data() + layout_.mem_dim,
            reinterpret_cast<uint8_t*>(payload),
            layout_.ssd_dim
        );
    }
    quant::quantize_compact_ex_bits<float>(
        rotated_point,
        rotated_center,
        layout_.padded_dim,
        layout_.ex_bits,
        payload + layout_.ssd_dim / 8,
        metric_,
        config_
    );
}

template void PointEncoder::encode(
    const float*, const float*, const float*, const float*, uint32_t, uint64_t, char*
);
template void PointEncoder::encode(
    const uint8_t*, const float*, const float*, const float*, uint32_t, uint64_t, char*
);

float query_norm(const float* rotated_query, size_t padded_dim) {
    return std::sqrt(dot_product<float>(rotated_query, rotated_query, padded_dim));
}

ProbeTerms probe_terms(
    MetricType metric,
    Routing routing,
    float distance,
    float query_norm,
    float center_norm,
    float center_sqr_norm
) {
    ProbeTerms terms;
    if (metric == METRIC_L2) {
        terms.residual_norm = distance;
        return terms;
    }
    if (routing == Routing::IRQ) {
        // distance estimates ||q / |q| - u_c||, so <q, u_c> = |q| (2 - distance^2) / 2.
        terms.query_centroid_ip =
            0.5F * (2.0F - distance * distance) * query_norm * center_norm;
        terms.residual_norm = std::sqrt(
            std::max(
                0.0F,
                (query_norm * query_norm) + (center_norm * center_norm) -
                    (2.0F * terms.query_centroid_ip)
            )
        );
        return terms;
    }
    // distance is 1 - <q, u_c>. The three terms nearly cancel for a query close to the
    // center, so they are combined in double.
    terms.query_centroid_ip = (1.0F - distance) * center_norm;
    const double squared = (static_cast<double>(query_norm) * query_norm) +
                           center_sqr_norm - (2.0 * terms.query_centroid_ip);
    terms.residual_norm = static_cast<float>(std::sqrt(std::max(0.0, squared)));
    return terms;
}

float probe_g_add(MetricType metric, const ProbeTerms& terms) {
    return metric == METRIC_L2 ? terms.residual_norm * terms.residual_norm
                               : -terms.query_centroid_ip;
}

void PrefixQuery::reset(
    const float* rotated_query, const Layout& layout, MetricType metric, bool high_accuracy
) {
    lut_scratch_.resize(layout.mem_dim * 4);
    if (high_accuracy) {
        lut_u16_scratch_.resize(layout.mem_dim * 4);
    }
    const ex_ipfunc ip_func =
        layout.ex_bits == 0 ? nullptr : select_excode_ipfunc(layout.ex_bits);
    query_wrapper_.reset(
        rotated_query,
        layout.mem_dim,
        layout.ex_bits,
        lut_scratch_.data(),
        high_accuracy ? lut_u16_scratch_.data() : nullptr,
        metric,
        high_accuracy
    );
    rotated_query_ = rotated_query;
    padded_dim_ = layout.padded_dim;
    mem_dim_ = layout.mem_dim;
    ssd_dim_ = layout.ssd_dim;
    ex_bits_ = layout.ex_bits;
    metric_ = metric;
    high_accuracy_ = high_accuracy;
    ip_func_ = ip_func;
    kbxsumq_ = std::accumulate(rotated_query, rotated_query + padded_dim_, 0.0F) *
               fastscan::detail::code_center(ex_bits_ + 1);
}

void PrefixQuery::set_probe(const ProbeTerms& terms) {
    query_wrapper_.set_g_add(terms.residual_norm, terms.query_centroid_ip);
}

void PrefixQuery::estimate(
    const char* block, float* estimated_distances, float* lower_bounds, float* ip_x0_qr
) const {
    split_batch_estdist(
        block,
        query_wrapper_,
        mem_dim_,
        estimated_distances,
        lower_bounds,
        ip_x0_qr,
        high_accuracy_
    );
}

float PrefixQuery::refine(
    const char* record, const ProbeTerms& terms, float ip_x0_qr
) const {
    assert(ex_bits_ != 0);
    const float suffix_ip = ssd_dim_ == 0 ? 0.0F
                                          : mask_ip_x0_q(
                                                rotated_query_ + mem_dim_,
                                                reinterpret_cast<const uint8_t*>(record),
                                                ssd_dim_
                                            );
    const RefineQuery query{rotated_query_, probe_g_add(metric_, terms), kbxsumq_};
    return split_distance_boosting(
        record + ssd_dim_ / 8, ip_func_, query, padded_dim_, ex_bits_, ip_x0_qr + suffix_ip
    );
}

void RawQuery::reset(const float* query, const Layout& layout, MetricType metric) {
    assert(layout.raw());
    padded_query_.resize(layout.padded_dim);
    std::copy(query, query + layout.dim, padded_query_.begin());
    std::fill(
        padded_query_.begin() + static_cast<std::ptrdiff_t>(layout.dim),
        padded_query_.end(),
        0.0F
    );
    padded_dim_ = layout.padded_dim;
    raw_type_ = *layout.raw_type;
    metric_ = metric;
    uint8_ip_ = raw_type_ == RawType::Uint8 && metric == METRIC_IP ? select_excode_ipfunc(8)
                                                                   : nullptr;
}

float RawQuery::distance(const char* record) const {
    const float* query = padded_query_.data();
    if (raw_type_ == RawType::Float32) {
        const auto* values = reinterpret_cast<const float*>(record);
        return metric_ == METRIC_L2 ? euclidean_sqr<float>(query, values, padded_dim_)
                                    : dot_product_dis<float>(query, values, padded_dim_);
    }
    const auto* values = reinterpret_cast<const uint8_t*>(record);
    return metric_ == METRIC_L2 ? simd::euclidean_sqr_fxu8(query, values, padded_dim_)
                                : 1.0F - uint8_ip_(query, values, padded_dim_);
}

}  // namespace rabitqlib::ivf_ssd::detail
