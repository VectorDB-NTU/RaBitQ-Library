#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "rabitqlib/core/detail/unsupported_type.hpp"
#include "rabitqlib/core/encoder.hpp"
#include "rabitqlib/core/metric.hpp"
#include "rabitqlib/core/types.hpp"

namespace rabitqlib {
// The binary-query preparation path supports float inputs only: the constructor, the
// copy and move constructors and assignments and set_g_add of SplitSingleQuery<float>
// are compiled in src/core/query.cpp, and constructing another type fails to compile.
// The accessors stay inline.
template <typename T>
class SplitSingleQuery {
   private:
    const T* rotated_query_;  // Borrowed; keep it alive and unchanged during scoring.
    std::vector<uint64_t> query_bin_;
    T G_add_ = 0;
    T G_k1xSumq_;
    T G_kbaseSumq_;
    T G_kbxSumq_;
    T G_error_ = 0;
    T delta_;
    T vl_;
    MetricType metric_type_ = METRIC_L2;

   public:
    static constexpr size_t kNumBits = 4;

    SplitSingleQuery(const SplitSingleQuery&);
    SplitSingleQuery(SplitSingleQuery&&) noexcept;
    SplitSingleQuery& operator=(SplitSingleQuery&&) noexcept;
    // Copies the owned codes before changing the borrowed query and corrections.
    SplitSingleQuery& operator=(const SplitSingleQuery& other);

    explicit SplitSingleQuery(
        const T* rotated_query,
        size_t padded_dim,
        size_t ex_bits,
        quant::RabitqConfig config,
        MetricType metric_type = METRIC_L2,
        size_t base_bits = 1
    );

    [[nodiscard]] size_t num_bits() const { return kNumBits; }

    [[nodiscard]] const uint64_t* query_bin() const { return query_bin_.data(); }

    [[nodiscard]] const T* rotated_query() const { return rotated_query_; }

    [[nodiscard]] T delta() const { return delta_; }

    [[nodiscard]] T vl() const { return vl_; }

    [[nodiscard]] T g_k1xsumq() const { return G_k1xSumq_; }

    // Equals g_k1xsumq() when base_bits == 1.
    [[nodiscard]] T g_kbase_sumq() const { return G_kbaseSumq_; }

    [[nodiscard]] T g_kbxsumq() const { return G_kbxSumq_; }

    [[nodiscard]] T g_add() const { return G_add_; }

    [[nodiscard]] T g_error() const { return G_error_; }

    // residual_norm is ||query - centroid||, not squared distance. For IP also
    // supply query_centroid_ip = dot(query, centroid). Set before scoring.
    // split_distance_boosting reads g_add() from this query. The estimators with g_add and
    // g_error parameters, such as split_single_estdist, do not: pass them g_add() and
    // g_error().
    void set_g_add(T residual_norm, T query_centroid_ip = 0);

    void set_g_error(T residual_norm) { G_error_ = residual_norm; }
};

// The primary definitions only reject: another type, or a float member whose explicit
// specialization below is missing, fails to compile.
template <typename T>
SplitSingleQuery<T>::SplitSingleQuery(
    const T*, size_t, size_t, quant::RabitqConfig, MetricType, size_t
) {
    static_assert(detail::kUnsupportedType<T>, "SplitSingleQuery supports only float");
}

template <typename T>
SplitSingleQuery<T>::SplitSingleQuery(const SplitSingleQuery&) {
    static_assert(detail::kUnsupportedType<T>, "SplitSingleQuery supports only float");
}

template <typename T>
SplitSingleQuery<T>::SplitSingleQuery(SplitSingleQuery&&) noexcept {
    static_assert(detail::kUnsupportedType<T>, "SplitSingleQuery supports only float");
}

template <typename T>
SplitSingleQuery<T>& SplitSingleQuery<T>::operator=(SplitSingleQuery&&) noexcept {
    static_assert(detail::kUnsupportedType<T>, "SplitSingleQuery supports only float");
    return *this;
}

template <typename T>
SplitSingleQuery<T>& SplitSingleQuery<T>::operator=(const SplitSingleQuery&) {
    static_assert(detail::kUnsupportedType<T>, "SplitSingleQuery supports only float");
    return *this;
}

template <typename T>
void SplitSingleQuery<T>::set_g_add(T, T) {
    static_assert(detail::kUnsupportedType<T>, "SplitSingleQuery supports only float");
}

template <>
SplitSingleQuery<float>::SplitSingleQuery(const SplitSingleQuery&);
template <>
SplitSingleQuery<float>::SplitSingleQuery(SplitSingleQuery&&) noexcept;
template <>
SplitSingleQuery<float>& SplitSingleQuery<float>::operator=(SplitSingleQuery&&) noexcept;
template <>
SplitSingleQuery<float>& SplitSingleQuery<float>::operator=(const SplitSingleQuery&);
template <>
SplitSingleQuery<float>::SplitSingleQuery(
    const float*, size_t, size_t, quant::RabitqConfig, MetricType, size_t
);
template <>
void SplitSingleQuery<float>::set_g_add(float, float);

}  // namespace rabitqlib
