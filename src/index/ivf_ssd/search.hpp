#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <vector>

#include "layout.hpp"
#include "rabitqlib/core/metric.hpp"
#include "rabitqlib/index/ivf_ssd_index.hpp"
#include "rabitqlib/index/types.hpp"

namespace rabitqlib {
template <typename T>
class Rotator;
}

// Scan one-bit codes in memory, read pages whose lower bounds pass the pruning
// threshold, and rerank their candidates.
namespace rabitqlib::ivf_ssd::detail {
class DirectFile;
class Router;

// Borrowed from the engine. Both center norm arrays are null for METRIC_L2.
struct StoredIndex {
    const Layout* layout = nullptr;
    const ClusterTable* clusters = nullptr;
    const char* codes = nullptr;  // clusters->code_bytes bytes
    const IdArray* ids = nullptr;
    MetricType metric = METRIC_L2;
    const Rotator<float>* rotator = nullptr;
    const Router* router = nullptr;
    const DirectFile* file = nullptr;
    const float* center_norms = nullptr;
    const float* center_sqr_norms = nullptr;
};

// The options of one search call with their defaults resolved.
struct QuerySettings {
    size_t k = 0;
    size_t nprobe = 0;
    size_t inner_nprobe = 0;
    size_t queue_depth = 0;
    float drain_alpha = 1;
    bool high_accuracy = true;
    size_t num_workers = 1;
};

[[nodiscard]] QuerySettings resolve_query_settings(
    const IvfSsdSearchOptions& options, size_t k, size_t num_queries, size_t num_clusters
);

// Ascending distance, with the same tie order as buffer::SearchBuffer.
template <class IdT>
class ResultBuffer {
   public:
    void reset(size_t capacity);
    void insert(IdT id, float distance);
    [[nodiscard]] size_t size() const { return size_; }
    [[nodiscard]] bool is_full() const { return size_ == capacity_; }
    // The k-th distance when full, else the largest float.
    [[nodiscard]] float top_dist() const;
    [[nodiscard]] IdT id(size_t i) const { return ids_[i]; }
    [[nodiscard]] float distance(size_t i) const { return distances_[i]; }

   private:
    std::vector<IdT> ids_;
    std::vector<float> distances_;
    size_t size_ = 0;
    size_t capacity_ = 0;
};

// For a full, nonempty buffer and alpha < 1, use the distance at rank
// round(alpha * k) clamped to [1, size()]. Otherwise use top_dist().
template <class IdT>
[[nodiscard]] float pruning_threshold(
    const ResultBuffer<IdT>& results, size_t k, float alpha
);

// Pending reads in ascending lower-bound order, newest first on ties.
class PendingPages {
   public:
    void reset();
    [[nodiscard]] bool empty() const { return size() == 0; }
    [[nodiscard]] size_t size() const { return entries_.size() - head_; }
    void insert(uint32_t slot, float lower_bound);
    // Requires !empty().
    [[nodiscard]] uint32_t front() const { return entries_[head_].slot; }
    void pop_front();
    // Remove the entries above `threshold` and append their slots to `pruned`.
    void prune_above(float threshold, std::vector<uint32_t>& pruned);

   private:
    struct Entry {
        uint32_t slot;
        float lower_bound;
    };
    void compact();

    std::vector<Entry> entries_;
    size_t head_ = 0;
};

class SearchWorker;

// Thread-safe pool scoped to one stored index.
class WorkerPool {
   public:
    WorkerPool();
    ~WorkerPool();
    WorkerPool(const WorkerPool&) = delete;
    WorkerPool& operator=(const WorkerPool&) = delete;

    // Workers on loan, returned to the pool on destruction.
    class Lease {
       public:
        Lease(Lease&& other) noexcept;
        Lease& operator=(Lease&&) = delete;
        Lease(const Lease&) = delete;
        Lease& operator=(const Lease&) = delete;
        ~Lease();
        [[nodiscard]] SearchWorker& operator[](size_t i) { return *workers_[i]; }

       private:
        friend class WorkerPool;
        Lease(WorkerPool& pool, std::vector<std::unique_ptr<SearchWorker>> workers);
        WorkerPool* pool_;
        std::vector<std::unique_ptr<SearchWorker>> workers_;
    };

    // Creates the workers that the pool lacks, each with a context for queue_depth reads.
    [[nodiscard]] Lease acquire(size_t count, const StoredIndex& index, size_t queue_depth);

    [[nodiscard]] size_t idle_workers() const;

   private:
    void give_back(std::vector<std::unique_ptr<SearchWorker>>& workers) noexcept;

    mutable std::mutex mutex_;
    std::vector<std::unique_ptr<SearchWorker>> idle_;
    // Idle workers and those on loan. idle_ has room for them all, so returning a lease
    // never allocates.
    size_t num_workers_ = 0;
};

// Rethrow the first exception after all workers finish. Outputs are then unspecified.
void search(
    const StoredIndex& index,
    WorkerPool& workers,
    const float* queries,
    size_t num_queries,
    size_t k,
    Id* ids,
    float* distances,
    const IvfSsdSearchOptions& options,
    IvfSsdSearchStats* stats
);

}  // namespace rabitqlib::ivf_ssd::detail
