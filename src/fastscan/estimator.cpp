#include "rabitqlib/fastscan/estimator.hpp"

#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include "qg_estimator.hpp"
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
}  // namespace rabitqlib
