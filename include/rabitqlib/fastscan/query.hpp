#pragma once

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "rabitqlib/core/metric.hpp"
#include "rabitqlib/fastscan/detail/lut.hpp"

namespace rabitqlib {
namespace fastscan::detail {
// Offset -(2^bits - 1) / 2 that centers an unsigned bits-bit code.
constexpr float code_center(size_t bits) {
    return -static_cast<float>((1 << bits) - 1) / 2.0F;
}
}  // namespace fastscan::detail

// BatchQuery and SplitBatchQuery are compiled in the library, in
// src/fastscan/query.cpp, for the types their static_asserts accept, so a consumer file
// compiled with other ISA flags does not emit its own copy of query preparation.

/**
 * @brief Own a standard FastScan LUT; the query input is not retained.
 */
template <typename T>
class BatchQuery {
    static_assert(
        std::is_same_v<T, float> || std::is_same_v<T, double>,
        "BatchQuery supports only float and double"
    );

   private:
    Lut<T> lookup_table_;  // Owns the prepared bytes; reset scratch is never retained.
    T G_add_ = 0;
    T G_k1xSumq_ = 0;
    MetricType metric_type_ = METRIC_L2;

    static Lut<T> make_lut(
        const T* rotated_query, size_t padded_dim, MetricType metric_type
    );

    static T query_correction(const T* rotated_query, size_t padded_dim);

   public:
    explicit BatchQuery() = default;

    explicit BatchQuery(
        const T* rotated_query, size_t padded_dim, MetricType metric_type = METRIC_L2
    );

    BatchQuery(const BatchQuery& other);
    BatchQuery(BatchQuery&& other) noexcept;
    // Copy assignment keeps the previous query if copying the table throws.
    BatchQuery& operator=(const BatchQuery& other);
    BatchQuery& operator=(BatchQuery&& other) noexcept;

    [[nodiscard]] T delta() const { return lookup_table_.delta(); }

    [[nodiscard]] T sum_vl_lut() const { return lookup_table_.sum_vl(); }

    [[nodiscard]] T g_k1xsumq() const { return G_k1xSumq_; }

    [[nodiscard]] T g_add() const { return G_add_; }

    // centroid_distance is squared L2, or 1 - dot(query, centroid) for IP.
    void set_g_add(T centroid_distance);

    /**
     * Reinitialize the query while reusing the lookup-table allocation.
     * lut_scratch needs padded_dim * 4 values of T (float for BatchQuery<float>).
     * Input and scratch are borrowed only for this call; neither is retained.
     * An optional correction must come from this exact rotated query.
     * A successful reset clears g_add; set the centroid correction before scoring.
     */
    void reset(
        const T* rotated_query,
        size_t padded_dim,
        T* lut_scratch,
        MetricType metric_type = METRIC_L2,
        const T* g_k1xsumq = nullptr
    );

    [[nodiscard]] size_t padded_dim() const { return lookup_table_.padded_dim(); }

    [[nodiscard]] const uint8_t* lut() const { return lookup_table_.lut(); }
};

template <typename T>
class SplitBatchQuery {
    static_assert(std::is_same_v<T, float>, "SplitBatchQuery supports only float");

   private:
    static void validate_parameters(size_t ex_bits, MetricType metric_type);

    static Lut<T> make_lut(
        const T* rotated_query,
        size_t padded_dim,
        size_t ex_bits,
        MetricType metric_type,
        bool use_hacc
    );

    // Borrowed until the next successful reset or destruction.
    const T* rotated_query_ = nullptr;
    Lut<T> lookup_table_;
    T G_add_ = 0;
    T G_error_ = 0;
    T G_k1xSumq_ = 0;
    T G_kbxSumq_ = 0;
    MetricType metric_type_ = METRIC_L2;

    void prepare_coefficients(const T* rotated_query, size_t padded_dim, size_t ex_bits);

   public:
    explicit SplitBatchQuery() = default;

    SplitBatchQuery(const SplitBatchQuery& other);
    SplitBatchQuery(SplitBatchQuery&& other) noexcept;
    // Copy assignment keeps the previous query if copying the table throws.
    SplitBatchQuery& operator=(const SplitBatchQuery& other);
    SplitBatchQuery& operator=(SplitBatchQuery&& other) noexcept;

    explicit SplitBatchQuery(
        const T* rotated_query,
        size_t padded_dim,
        size_t ex_bits,
        MetricType metric_type = METRIC_L2,
        bool use_hacc = true
    );

    /**
     * Reuse owned LUT storage; only first preparation or growth may allocate.
     * Scratch: padded_dim * 4 values of T, plus the same count of uint16_t for
     * HACC (nullptr otherwise). Scratch is call-only; buffers must not overlap
     * each other, the query or LUT. The query remains borrowed for refinement.
     * ex_bits: [0, 8]. Success clears g_add/g_error; call set_g_add before scoring.
     * Invalid arguments or allocation failure preserve the previous state.
     */
    void reset(
        const T* rotated_query,
        size_t padded_dim,
        size_t ex_bits,
        T* lut_scratch,
        uint16_t* lut_u16_scratch,
        MetricType metric_type = METRIC_L2,
        bool use_hacc = true
    );
    [[nodiscard]] const T* rotated_query() const { return rotated_query_; }

    [[nodiscard]] T delta() const { return lookup_table_.delta(); }

    [[nodiscard]] T sum_vl_lut() const { return lookup_table_.sum_vl(); }

    [[nodiscard]] T g_k1xsumq() const { return G_k1xSumq_; }

    [[nodiscard]] T g_kbxsumq() const { return G_kbxSumq_; }

    [[nodiscard]] T g_add() const { return G_add_; }

    [[nodiscard]] T g_error() const { return G_error_; }

    // residual_norm is ||query - centroid|| for both metrics (not squared distance).
    // For IP supply query_centroid_ip = dot(query, centroid); estimates use 1 - dot.
    void set_g_add(T residual_norm, T query_centroid_ip = 0);

    [[nodiscard]] bool use_hacc() const { return lookup_table_.use_hacc(); }

    [[nodiscard]] size_t padded_dim() const { return lookup_table_.padded_dim(); }

    [[nodiscard]] const uint8_t* lut() const { return lookup_table_.lut(); }
};

extern template class BatchQuery<float>;
extern template class BatchQuery<double>;
extern template class SplitBatchQuery<float>;

}  // namespace rabitqlib
