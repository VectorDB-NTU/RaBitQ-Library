#include "rabitqlib/fastscan/estimator.hpp"

#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include "qg_estimator.hpp"
#include "rabitqlib/fastscan/detail/estimator_dispatch.hpp"
#include "rabitqlib/fastscan/fastscan.hpp"
#include "rabitqlib/fastscan/query.hpp"

namespace rabitqlib {
// Compiled without ISA flags: the correction loop follows the library's baseline flags.
template <>
void qg_batch_estdist<double, int32_t>(
    const char* batch_data,
    const BatchQuery<double>& query_wrapper,
    size_t padded_dim,
    double* estimated_distances
) {
    if (padded_dim == 0 || query_wrapper.padded_dim() != padded_dim) {
        throw std::invalid_argument(
            "FastScan scoring requires a prepared query with matching dimension"
        );
    }
    fastscan::detail::qg_batch_estdist_impl<double, fastscan::accumulate>(
        batch_data, query_wrapper, padded_dim, estimated_distances
    );
}

void split_batch_estdist(
    const char* batch_data,
    const SplitBatchQuery<float>& query_wrapper,
    float* estimated_distances,
    float* lower_bounds,
    float* ip_x0_qr
) {
    // The checked form rejects an unprepared query (padded_dim() == 0).
    split_batch_estdist(
        batch_data,
        query_wrapper,
        query_wrapper.padded_dim(),
        estimated_distances,
        lower_bounds,
        ip_x0_qr,
        query_wrapper.use_hacc()
    );
}

uint32_t qg_batch_estdist_mask(
    const char* batch_data,
    const BatchQuery<float>& query_wrapper,
    size_t padded_dim,
    float* estimated_distances,
    float threshold
) {
    if (padded_dim == 0 || query_wrapper.padded_dim() != padded_dim) {
        throw std::invalid_argument(
            "FastScan scoring requires a prepared query with matching dimension"
        );
    }
    return simd::qg_batch_estdist_mask(
        batch_data, query_wrapper, padded_dim, estimated_distances, threshold
    );
}
}  // namespace rabitqlib
