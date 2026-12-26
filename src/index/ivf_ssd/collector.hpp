#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "layout.hpp"

namespace rabitqlib::ivf_ssd::detail {

// Fraction of the memory budget available to add and save.
inline constexpr double kUsableBudgetFraction = 0.85;
// A save group shares this fraction of transient memory with its sort buffers.
inline constexpr double kGroupMemoryFraction = 0.75;
// Each record needs a pointer and a sort entry.
inline constexpr uint64_t kOrderBytesPerRecord = 32;
// Target limits for the rotated rows encoded at once and the records staged by add.
inline constexpr size_t kMaxComputeBlockBytes = size_t{128} << 20;
inline constexpr size_t kMaxStageBytes = size_t{8} << 30;

[[nodiscard]] uint64_t save_worker_bytes(const Layout& layout);

// Transient memory excludes the resident index and each save worker's page buffer.
struct BudgetShare {
    uint64_t usable_bytes = 0;
    uint64_t transient_bytes = 0;
    size_t block_rows = 0;     // Rows encoded at once by add.
    size_t stage_bytes = 0;    // Capacity of each staging buffer.
    uint64_t group_bytes = 0;  // Record bytes per save group, excluding ordering memory.
};

// Throws std::invalid_argument if no transient memory remains.
[[nodiscard]] BudgetShare share_budget(
    size_t budget_bytes,
    uint64_t resident_bytes,
    size_t num_workers,
    uint64_t worker_bytes,
    size_t record_bytes,
    size_t padded_dim
);

// A bucket covers consecutive clusters and preserves record insertion order.
// Scratch builds create a private directory on first flush and remove it on destruction.
// Only const operations may run concurrently.
class Collector {
   public:
    // The state before an add, which rollback() restores.
    struct Mark {
        std::vector<uint64_t> bucket_lengths;
        std::vector<uint64_t> cluster_counts;
    };

    // Use KeptRecord::bytes() for record_bytes. The scratch parent must already exist.
    Collector(
        size_t num_clusters, size_t record_bytes, std::optional<std::string> scratch_parent
    );
    ~Collector();
    Collector(const Collector&) = delete;
    Collector& operator=(const Collector&) = delete;

    [[nodiscard]] size_t num_clusters() const { return num_clusters_; }
    [[nodiscard]] size_t record_bytes() const { return record_bytes_; }
    [[nodiscard]] size_t num_buckets() const { return bucket_lengths_.size(); }
    [[nodiscard]] size_t bucket_of(size_t cluster_id) const;
    // Clusters [first_cluster(b), first_cluster(b + 1)) belong to bucket b.
    [[nodiscard]] size_t first_cluster(size_t bucket) const;
    // Records of each cluster, including staged ones.
    [[nodiscard]] const std::vector<uint64_t>& cluster_counts() const {
        return cluster_counts_;
    }
    // Bytes of records in bucket b after the last flush.
    [[nodiscard]] uint64_t bucket_bytes(size_t bucket) const {
        return bucket_lengths_[bucket];
    }
    [[nodiscard]] bool budgeted() const { return scratch_parent_.has_value(); }
    // The private directory of the scratch files; empty before the first flush.
    [[nodiscard]] const std::string& scratch_dir() const { return scratch_dir_; }

    // Requires no staged records.
    [[nodiscard]] Mark mark() const;
    // Discard staged records and restore counts and lengths. Cut the scratch files to the
    // restored lengths to free their space; bytes left by a failure to do so are ignored.
    void rollback(const Mark& mark) noexcept;
    // Flush threshold for scratch files. Requires no staged records.
    void set_stage_bytes(size_t stage_bytes);
    [[nodiscard]] size_t stage_bytes() const { return stage_bytes_; }
    // Flush when full. The caller must roll back if append throws.
    void append(const char* records, size_t num_records, size_t num_threads);
    // Write the staged records to their buckets and free the staging buffers.
    void flush(size_t num_threads);

    void read_bucket(size_t bucket, uint64_t offset, size_t size, char* out) const;
    // The records of a memory bucket; nullptr with scratch files.
    [[nodiscard]] const char* memory_bucket(size_t bucket) const;
    // Drop a bucket's records and delete its file.
    void release_bucket(size_t bucket) noexcept;

    // Copy an oversized bucket into one file per cluster range, keeping the original.
    // Ranges start at first_cluster(bucket) and end at successive exclusive range_ends.
    // The read and sort buffers share buffer_bytes. Both hold the same number of
    // whole records.
    void split_bucket(
        size_t bucket,
        const std::vector<size_t>& range_ends,
        uint64_t buffer_bytes,
        size_t num_threads
    );
    // Bytes of each part of the last split_bucket.
    [[nodiscard]] uint64_t part_bytes(size_t part) const { return part_lengths_[part]; }
    void read_part(size_t part, char* out) const;
    void release_part(size_t part) noexcept;

   private:
    // Only the first bucket_lengths_[b] bytes hold records.
    struct MemoryBucket {
        std::unique_ptr<char[]> data;
        uint64_t capacity = 0;
    };

    [[nodiscard]] std::string bucket_path(size_t bucket) const;
    [[nodiscard]] std::string part_path(size_t part) const;
    void ensure_scratch_directory();
    void append_to_memory(const char* records, size_t num_records);
    void flush_stage(size_t num_threads);
    void free_stage() noexcept;

    size_t num_clusters_;
    size_t record_bytes_;
    std::optional<std::string> scratch_parent_;
    std::string scratch_dir_;  // created by the first flush that writes a file
    size_t stage_bytes_ = 0;   // 0: each append staged whole
    std::vector<uint64_t> bucket_lengths_;
    std::vector<uint64_t> cluster_counts_;
    std::vector<MemoryBucket> memory_buckets_;  // without a scratch directory
    // Both buffers have room for stage_records_ records.
    std::unique_ptr<char[]> stage_;
    std::unique_ptr<char[]> sorted_stage_;
    size_t stage_records_ = 0;
    size_t staged_records_ = 0;
    // Parts of the last split_bucket.
    size_t parts_bucket_ = 0;
    std::vector<uint64_t> part_lengths_;
};

// Buffer, size and offset must be page-aligned. Disjoint writes may run concurrently.
using PageWrite = std::function<void(const char* data, size_t size, uint64_t offset)>;

// Each group holds consecutive clusters whose records fit in group_bytes. It covers
// whole buckets or a range of clusters that split_bucket copies from one oversized
// bucket. Without a budget, one group holds all records.
struct SavePlan {
    struct Group {
        size_t first_cluster = 0;
        size_t end_cluster = 0;  // one past the last cluster
        uint64_t record_bytes = 0;
        // On the first group of a split bucket, the size of that bucket; otherwise 0.
        uint64_t split_bytes = 0;
    };
    std::vector<Group> groups;
    uint64_t group_bytes = 0;  // the limit on record_bytes
};

// Omit group_bytes for an unbudgeted build. Throws std::invalid_argument if one
// cluster exceeds the group limit.
[[nodiscard]] SavePlan plan_save(
    const Collector& collector, std::optional<uint64_t> group_bytes
);

// Free space needed to write the companion and main_bytes of the main file. With
// frees_scratch, the scratch files are on the same file system: each group's records make
// room once its pages are written, and the copy of a split bucket takes room.
[[nodiscard]] uint64_t space_needed(
    const ClusterTable& clusters,
    const SavePlan& plan,
    uint64_t main_bytes,
    bool frees_scratch
);

struct BuiltLists {
    ByteStorage codes;  // ClusterTable::code_bytes bytes of FastScan blocks
    IdArray ids;        // num_points IDs in stored order
    uint64_t build_id = 0;
};

// Build the stored lists and write the companion data pages through write_pages as
// specified in docs/formats.md. The cluster table and save plan must describe the
// flushed records. A budgeted build releases each group after writing it. The output
// is independent of num_threads.
[[nodiscard]] BuiltLists build_lists(
    const Layout& layout,
    const ClusterTable& clusters,
    const SavePlan& plan,
    unsigned id_bits,
    uint64_t fingerprint,
    Collector& collector,
    const PageWrite& write_pages,
    size_t num_threads
);

}  // namespace rabitqlib::ivf_ssd::detail
