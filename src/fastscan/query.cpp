#include "rabitqlib/fastscan/query.hpp"

#include <cstddef>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <utility>

#include "rabitqlib/core/metric.hpp"
#include "rabitqlib/fastscan/detail/lut.hpp"

namespace rabitqlib {

// The copy and move operations are written out: MSVC does not emit special members
// defaulted outside the class for explicit instantiations, and defaulting them inside
// the class would let consumers emit their own copies. Copy assignment copies the
// table first, which keeps the previous state if that throws.

template <typename T>
Lut<T> BatchQuery<T>::make_lut(
    const T* rotated_query, size_t padded_dim, MetricType metric_type
) {
    validate_metric_type(metric_type);
    return Lut<T>(rotated_query, padded_dim);
}

template <typename T>
T BatchQuery<T>::query_correction(const T* rotated_query, size_t padded_dim) {
    constexpr float c_1 = fastscan::detail::code_center(1);
    const T sumq =
        std::accumulate(rotated_query, rotated_query + padded_dim, static_cast<T>(0));
    return sumq * c_1;
}

template <typename T>
BatchQuery<T>::BatchQuery(const T* rotated_query, size_t padded_dim, MetricType metric_type)
    : lookup_table_(make_lut(rotated_query, padded_dim, metric_type))
    , metric_type_(metric_type) {
    G_k1xSumq_ = query_correction(rotated_query, padded_dim);
}

template <typename T>
BatchQuery<T>::BatchQuery(const BatchQuery& other)
    : lookup_table_(other.lookup_table_)
    , G_add_(other.G_add_)
    , G_k1xSumq_(other.G_k1xSumq_)
    , metric_type_(other.metric_type_) {}

template <typename T>
BatchQuery<T>::BatchQuery(BatchQuery&& other) noexcept
    : lookup_table_(std::move(other.lookup_table_))
    , G_add_(other.G_add_)
    , G_k1xSumq_(other.G_k1xSumq_)
    , metric_type_(other.metric_type_) {}

template <typename T>
BatchQuery<T>& BatchQuery<T>::operator=(const BatchQuery& other) {
    lookup_table_ = other.lookup_table_;
    G_add_ = other.G_add_;
    G_k1xSumq_ = other.G_k1xSumq_;
    metric_type_ = other.metric_type_;
    return *this;
}

template <typename T>
BatchQuery<T>& BatchQuery<T>::operator=(BatchQuery&& other) noexcept {
    lookup_table_ = std::move(other.lookup_table_);
    G_add_ = other.G_add_;
    G_k1xSumq_ = other.G_k1xSumq_;
    metric_type_ = other.metric_type_;
    return *this;
}

template <typename T>
void BatchQuery<T>::set_g_add(T centroid_distance) {
    // IP encoder factors already include the constant 1.
    G_add_ = metric_type_ == METRIC_IP ? centroid_distance - T{1} : centroid_distance;
}

template <typename T>
void BatchQuery<T>::reset(
    const T* rotated_query,
    size_t padded_dim,
    T* lut_scratch,
    MetricType metric_type,
    const T* g_k1xsumq
) {
    validate_metric_type(metric_type);
    // Reject invalid input before changing the correction metadata.
    lookup_table_.reset(rotated_query, padded_dim, lut_scratch);
    metric_type_ = metric_type;

    G_k1xSumq_ =
        g_k1xsumq != nullptr ? *g_k1xsumq : query_correction(rotated_query, padded_dim);
    G_add_ = 0;
}

template <typename T>
void SplitBatchQuery<T>::validate_parameters(size_t ex_bits, MetricType metric_type) {
    if (ex_bits > 8) {
        throw std::invalid_argument("SplitBatchQuery requires ex_bits in [0, 8]");
    }
    validate_metric_type(metric_type);
}

template <typename T>
Lut<T> SplitBatchQuery<T>::make_lut(
    const T* rotated_query,
    size_t padded_dim,
    size_t ex_bits,
    MetricType metric_type,
    bool use_hacc
) {
    validate_parameters(ex_bits, metric_type);
    return Lut<T>(rotated_query, padded_dim, use_hacc);
}

template <typename T>
void SplitBatchQuery<T>::prepare_coefficients(
    const T* rotated_query, size_t padded_dim, size_t ex_bits
) {
    constexpr float c_1 = fastscan::detail::code_center(1);
    const float c_b = fastscan::detail::code_center(ex_bits + 1);
    const T sumq =
        std::accumulate(rotated_query, rotated_query + padded_dim, static_cast<T>(0));

    G_k1xSumq_ = sumq * c_1;
    G_kbxSumq_ = sumq * c_b;
}

template <typename T>
SplitBatchQuery<T>::SplitBatchQuery(const SplitBatchQuery& other)
    : rotated_query_(other.rotated_query_)
    , lookup_table_(other.lookup_table_)
    , G_add_(other.G_add_)
    , G_error_(other.G_error_)
    , G_k1xSumq_(other.G_k1xSumq_)
    , G_kbxSumq_(other.G_kbxSumq_)
    , metric_type_(other.metric_type_) {}

template <typename T>
SplitBatchQuery<T>::SplitBatchQuery(SplitBatchQuery&& other) noexcept
    : rotated_query_(other.rotated_query_)
    , lookup_table_(std::move(other.lookup_table_))
    , G_add_(other.G_add_)
    , G_error_(other.G_error_)
    , G_k1xSumq_(other.G_k1xSumq_)
    , G_kbxSumq_(other.G_kbxSumq_)
    , metric_type_(other.metric_type_) {}

template <typename T>
SplitBatchQuery<T>& SplitBatchQuery<T>::operator=(const SplitBatchQuery& other) {
    // Keep the borrowed query and corrections paired with the LUT if copying fails.
    lookup_table_ = other.lookup_table_;
    rotated_query_ = other.rotated_query_;
    G_add_ = other.G_add_;
    G_error_ = other.G_error_;
    G_k1xSumq_ = other.G_k1xSumq_;
    G_kbxSumq_ = other.G_kbxSumq_;
    metric_type_ = other.metric_type_;
    return *this;
}

template <typename T>
SplitBatchQuery<T>& SplitBatchQuery<T>::operator=(SplitBatchQuery&& other) noexcept {
    rotated_query_ = other.rotated_query_;
    lookup_table_ = std::move(other.lookup_table_);
    G_add_ = other.G_add_;
    G_error_ = other.G_error_;
    G_k1xSumq_ = other.G_k1xSumq_;
    G_kbxSumq_ = other.G_kbxSumq_;
    metric_type_ = other.metric_type_;
    return *this;
}

template <typename T>
SplitBatchQuery<T>::SplitBatchQuery(
    const T* rotated_query,
    size_t padded_dim,
    size_t ex_bits,
    MetricType metric_type,
    bool use_hacc
)
    : rotated_query_(rotated_query)
    , lookup_table_(make_lut(rotated_query, padded_dim, ex_bits, metric_type, use_hacc))
    , metric_type_(metric_type) {
    prepare_coefficients(rotated_query, padded_dim, ex_bits);
}

template <typename T>
void SplitBatchQuery<T>::reset(
    const T* rotated_query,
    size_t padded_dim,
    size_t ex_bits,
    T* lut_scratch,
    uint16_t* lut_u16_scratch,
    MetricType metric_type,
    bool use_hacc
) {
    validate_parameters(ex_bits, metric_type);
    // Validate and grow before changing the borrowed pointer or corrections.
    lookup_table_.reset(rotated_query, padded_dim, lut_scratch, lut_u16_scratch, use_hacc);
    rotated_query_ = rotated_query;
    metric_type_ = metric_type;
    prepare_coefficients(rotated_query, padded_dim, ex_bits);
    G_add_ = 0;
    G_error_ = 0;
}

template <typename T>
void SplitBatchQuery<T>::set_g_add(T residual_norm, T query_centroid_ip) {
    if (metric_type_ == METRIC_L2) {
        G_add_ = residual_norm * residual_norm;
        G_error_ = residual_norm;
    } else if (metric_type_ == METRIC_IP) {
        G_add_ = -query_centroid_ip;
        G_error_ = residual_norm;
    }
}

template class BatchQuery<float>;
template class BatchQuery<double>;
template class SplitBatchQuery<float>;

}  // namespace rabitqlib
