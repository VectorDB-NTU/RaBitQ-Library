#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include "rabitqlib/core/detail/unsupported_type.hpp"
#include "rabitqlib/fastscan/detail/estimator_dispatch.hpp"
#include "rabitqlib/fastscan/query.hpp"

namespace rabitqlib {
/**
 * @brief Use FastScan to estimate batch distance
 *
 * @param batch_data codes and factors in fastscan/data_layout.hpp's BatchDataMap layout
 * @param query_wrapper prepared query with the matching centroid correction already set
 * @param padded_dim dim, must be multiple of 16
 * @param estimated_distances estimated distance
 * @param lower_bounds lower endpoint of the probabilistic distance interval;
 *                     not a deterministic bound for every query
 * @param ip_x0_qr  intermediate result for re-ranking
 * @param use_hacc must match the mode used to prepare query_wrapper
 * All three output buffers need 32 floats, including for a partial batch.
 * Throws std::invalid_argument for an unprepared or mismatched query.
 * The margin is f_error * g_error; see docs/docs/rabitq/estimator.md,
 * "Distance Estimation", for the factor definitions and probabilistic limits.
 */
inline void split_batch_estdist(
    const char* batch_data,
    const SplitBatchQuery<float>& query_wrapper,
    size_t padded_dim,
    float* estimated_distances,
    float* lower_bounds,
    float* ip_x0_qr,
    bool use_hacc
) {
    if (padded_dim == 0 || query_wrapper.padded_dim() != padded_dim) {
        throw std::invalid_argument(
            "FastScan scoring requires a prepared query with matching dimension"
        );
    }
    if (query_wrapper.use_hacc() != use_hacc) {
        throw std::invalid_argument("FastScan scoring mode must match the prepared query");
    }
    simd::split_batch_estdist(
        batch_data,
        query_wrapper,
        padded_dim,
        estimated_distances,
        lower_bounds,
        ip_x0_qr,
        use_hacc
    );
}

/**
 * split_batch_estdist with the dimension and scoring mode the query was prepared with
 * (query_wrapper.padded_dim() and use_hacc()), so they cannot disagree with it.
 * All three output buffers need 32 floats, including for a partial batch. Throws
 * std::invalid_argument for an unprepared query without writing any output.
 * Compiled in the library (src/fastscan/estimator.cpp).
 */
void split_batch_estdist(
    const char* batch_data,
    const SplitBatchQuery<float>& query_wrapper,
    float* estimated_distances,
    float* lower_bounds,
    float* ip_x0_qr
);

/**
 * Estimate distances from QGBatchDataMap without producing refinement or error terms.
 * estimated_distances needs 32 values of T, even for a partial batch.
 * Throws std::invalid_argument for an unprepared or mismatched query.
 * T is float or double and TA is int32_t. The float path forwards to the dispatched
 * kernel; the double path is compiled in the library (src/fastscan/estimator.cpp).
 */
template <typename T, typename TA = int32_t>
void qg_batch_estdist(const char*, const BatchQuery<T>&, size_t, T*) {
    static_assert(
        rabitqlib::detail::kUnsupportedType<T, TA>,
        "qg_batch_estdist supports only float or double with int32_t accumulation"
    );
}

template <>
inline void qg_batch_estdist<float, int32_t>(
    const char* batch_data,
    const BatchQuery<float>& query_wrapper,
    size_t padded_dim,
    float* estimated_distances
) {
    if (padded_dim == 0 || query_wrapper.padded_dim() != padded_dim) {
        throw std::invalid_argument(
            "FastScan scoring requires a prepared query with matching dimension"
        );
    }
    simd::qg_batch_estdist(batch_data, query_wrapper, padded_dim, estimated_distances);
}

template <>
void qg_batch_estdist<double, int32_t>(
    const char* batch_data,
    const BatchQuery<double>& query_wrapper,
    size_t padded_dim,
    double* estimated_distances
);

/**
 * qg_batch_estdist<float> that also returns a candidate mask: bit `lane` is set when
 * estimated_distances[lane] is not greater than threshold, so a NaN estimate is a
 * candidate. All 32 lanes are scored and reported; the caller masks off the lanes past
 * a partial batch. estimated_distances needs 32 floats.
 * Throws std::invalid_argument for an unprepared or mismatched query without writing
 * any output. Compiled in the library (src/fastscan/estimator.cpp).
 */
uint32_t qg_batch_estdist_mask(
    const char* batch_data,
    const BatchQuery<float>& query_wrapper,
    size_t padded_dim,
    float* estimated_distances,
    float threshold
);

}  // namespace rabitqlib
