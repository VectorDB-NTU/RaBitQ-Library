#pragma once

#include <cstddef>

#include "rabitqlib/index/detail/visited_set_fwd.hpp"
#include "rabitqlib/index/types.hpp"

namespace rabitqlib {
template <typename T>
class SplitSingleQuery;
namespace buffer {
template <typename T>
class SearchBuffer;
}  // namespace buffer
}  // namespace rabitqlib

namespace rabitqlib::hnsw {
class HierarchicalNSW;
namespace detail {
// Graph traversal for one prepared query, compiled once per ISA. Query preparation,
// the visited set, the ef_search-sized search_pool and result formatting stay in
// generic code so that only these functions are built with ISA flags. Fills
// `nearest` (capacity k) in ascending distance order and returns the number of results.
using SearchLayersFn = size_t (*)(
    const HierarchicalNSW& index,
    const SplitSingleQuery<float>& query_wrapper,
    const float* q_to_centroids,
    VisitedSet& visited,
    buffer::SearchBuffer<float>& search_pool,
    size_t k,
    AnnCandidate<float>* nearest
);
}  // namespace detail
}  // namespace rabitqlib::hnsw
