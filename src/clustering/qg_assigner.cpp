#include "rabitqlib/clustering/detail/qg_assigner.hpp"

#include <utility>

namespace rabitqlib::clustering::detail {

// A moved object is an rvalue that no other thread may use, so the moves take no
// lock and cannot throw; the target keeps its own fresh mutex.
CentroidGraphCache::CentroidGraphCache(CentroidGraphCache&& other) noexcept
    : entry_(std::move(other.entry_)) {}

CentroidGraphCache& CentroidGraphCache::operator=(CentroidGraphCache&& other) noexcept {
    entry_ = std::move(other.entry_);
    return *this;
}

}  // namespace rabitqlib::clustering::detail
