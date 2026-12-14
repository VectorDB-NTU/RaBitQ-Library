#pragma once

#include <cstddef>
#include <memory>
#include <mutex>

#include "rabitqlib/index/types.hpp"

// The centroid-graph cache a trained QGKMeans or QGEMeans model keeps for assign(),
// compiled in src/clustering/qg_assigner.cpp with the assigner it caches.
namespace rabitqlib::clustering::detail {

struct QGGraphSettings;

// Graph over a model's centroids for stateless assignment, rebuilt when the
// centroids or graph settings differ from those it was built from. Copies share
// the immutable graph; each object has its own lock. Moves are not synchronized
// and leave the source empty. A cached graph keeps no builder or search scratch.
class CentroidGraphCache {
    struct Entry;

    mutable std::mutex mutex_;
    mutable std::shared_ptr<const Entry> entry_;

    [[nodiscard]] std::shared_ptr<const Entry> snapshot() const;

    friend struct CentroidGraphCacheTestAccess;

   public:
    CentroidGraphCache() noexcept;
    CentroidGraphCache(const CentroidGraphCache& other);
    CentroidGraphCache& operator=(const CentroidGraphCache& other);
    CentroidGraphCache(CentroidGraphCache&& other) noexcept;
    CentroidGraphCache& operator=(CentroidGraphCache&& other) noexcept;
    ~CentroidGraphCache();

    void clear();

    // Requires k * d validated centroid coordinates and validated settings;
    // component prefixes the error messages.
    void assign(
        size_t d,
        size_t k,
        const float* centroids,
        const QGGraphSettings& settings,
        const char* component,
        const float* x,
        size_t n,
        PID* assignments,
        float* distances
    ) const;
};

}  // namespace rabitqlib::clustering::detail
