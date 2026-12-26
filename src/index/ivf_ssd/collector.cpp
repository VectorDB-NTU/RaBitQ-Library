#include "collector.hpp"

#include <fcntl.h>
#include <sys/types.h>
#include <unistd.h>

#include <algorithm>
#include <cassert>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include "../common/parallel_for.hpp"
#include "codec.hpp"
#include "rabitqlib/utils/path.hpp"
#include "rabitqlib/utils/tools.hpp"

namespace rabitqlib::ivf_ssd::detail {
namespace {
[[noreturn]] void throw_scratch_error(
    const char* action, const std::string& path, int error
) {
    throw std::runtime_error(
        std::string("IVF-SSD cannot ") + action + " scratch file " + path + ": " +
        std::generic_category().message(error)
    );
}

// Only an explicit close() reports errors.
class Descriptor {
   public:
    explicit Descriptor(int fd) : fd_(fd) {}
    ~Descriptor() {
        if (fd_ >= 0) {
            ::close(fd_);
        }
    }
    Descriptor(const Descriptor&) = delete;
    Descriptor& operator=(const Descriptor&) = delete;

    [[nodiscard]] int get() const { return fd_; }
    // Returns the error of close, or 0.
    int close() {
        const int fd = fd_;
        fd_ = -1;
        return ::close(fd) == 0 ? 0 : errno;
    }

   private:
    int fd_;
};

// Create scratch files with mode 0600. Resume after short writes and retry on EINTR.
void write_scratch(
    const std::string& path, int extra_flags, const char* data, size_t size, uint64_t offset
) {
    const int flags = O_WRONLY | O_CREAT | extra_flags;
    Descriptor file(::open(path.c_str(), flags, 0600));
    if (file.get() < 0) {
        throw_scratch_error("open", path, errno);
    }
    while (size != 0) {
        const ssize_t written =
            ::pwrite(file.get(), data, size, static_cast<off_t>(offset));
        if (written < 0) {
            if (errno == EINTR) {
                continue;
            }
            throw_scratch_error("write", path, errno);
        }
        if (written == 0) {
            throw_scratch_error("write", path, EIO);
        }
        data += written;
        size -= static_cast<size_t>(written);
        offset += static_cast<uint64_t>(written);
    }
    const int error = file.close();
    if (error != 0) {
        throw_scratch_error("close", path, error);
    }
}

void read_scratch(const std::string& path, uint64_t offset, size_t size, char* out) {
    const Descriptor file(::open(path.c_str(), O_RDONLY));
    if (file.get() < 0) {
        throw_scratch_error("open", path, errno);
    }
    while (size != 0) {
        const ssize_t count = ::pread(file.get(), out, size, static_cast<off_t>(offset));
        if (count < 0) {
            if (errno == EINTR) {
                continue;
            }
            throw_scratch_error("read", path, errno);
        }
        if (count == 0) {
            throw std::runtime_error(
                "IVF-SSD scratch file " + path + " ends before its records"
            );
        }
        out += count;
        size -= static_cast<size_t>(count);
        offset += static_cast<uint64_t>(count);
    }
}

void remove_file(const std::string& path) noexcept { ::unlink(path.c_str()); }

void remove_directory(const std::string& path) noexcept {
    if (path.empty()) {
        return;
    }
    try {
        std::error_code ignored;
        std::filesystem::remove_all(io_impl::filesystem_path(path), ignored);
    } catch (...) {  // NOLINT(bugprone-empty-catch): cleanup must not throw.
    }
}

// Compute byte offsets by prefix sum and return the nonempty buckets.
std::vector<size_t> bucket_starts(
    const std::vector<uint64_t>& bytes, std::vector<uint64_t>& starts
) {
    std::vector<size_t> touched;
    uint64_t offset = 0;
    for (size_t bucket = 0; bucket < bytes.size(); ++bucket) {
        starts[bucket] = offset;
        offset += bytes[bucket];
        if (bytes[bucket] != 0) {
            touched.push_back(bucket);
        }
    }
    return touched;
}
}  // namespace

uint64_t save_worker_bytes(const Layout& layout) {
    // The largest chunk of read units that a worker writes at once.
    const uint64_t units = std::max<size_t>(1, kWriteChunkPages / layout.pages_per_read);
    return checked_mul(units, layout.read_bytes);
}

BudgetShare share_budget(
    size_t budget_bytes,
    uint64_t resident_bytes,
    size_t num_workers,
    uint64_t worker_bytes,
    size_t record_bytes,
    size_t padded_dim
) {
    assert(padded_dim != 0);
    BudgetShare share;
    share.usable_bytes =
        static_cast<uint64_t>(kUsableBudgetFraction * static_cast<double>(budget_bytes));
    const uint64_t needed =
        checked_add(resident_bytes, checked_mul(num_workers, worker_bytes));
    if (share.usable_bytes <= needed) {
        throw std::invalid_argument(
            "memory_budget_bytes cannot hold this index: " + std::to_string(needed) +
            " bytes needed, " + std::to_string(share.usable_bytes) + " usable"
        );
    }
    share.transient_bytes = share.usable_bytes - needed;
    const uint64_t eighth = share.transient_bytes / 8;
    const uint64_t block_bytes = std::min<uint64_t>(kMaxComputeBlockBytes, eighth);
    share.block_rows = static_cast<size_t>(
        std::max<uint64_t>(1, block_bytes / (sizeof(float) * padded_dim))
    );
    share.stage_bytes = static_cast<size_t>(std::max<uint64_t>(
        std::min<uint64_t>(kMaxStageBytes, eighth),
        checked_mul(share.block_rows, record_bytes)
    ));
    // Reserve space for sort entries as well as records.
    share.group_bytes = static_cast<uint64_t>(
        kGroupMemoryFraction * static_cast<double>(share.transient_bytes) *
        static_cast<double>(record_bytes) /
        static_cast<double>(record_bytes + kOrderBytesPerRecord)
    );
    return share;
}

Collector::Collector(
    size_t num_clusters, size_t record_bytes, std::optional<std::string> scratch_parent
)
    : num_clusters_(num_clusters)
    , record_bytes_(record_bytes)
    , scratch_parent_(std::move(scratch_parent)) {
    assert(num_clusters != 0 && record_bytes != 0);
    const size_t num_buckets = std::min(num_clusters, kMaxBuckets);
    bucket_lengths_.assign(num_buckets, 0);
    cluster_counts_.assign(num_clusters, 0);
    if (!budgeted()) {
        memory_buckets_.resize(num_buckets);
    }
}

Collector::~Collector() { remove_directory(scratch_dir_); }

size_t Collector::bucket_of(size_t cluster_id) const {
    return static_cast<size_t>(
        static_cast<uint64_t>(cluster_id) * num_buckets() / num_clusters_
    );
}

size_t Collector::first_cluster(size_t bucket) const {
    // The smallest cluster c with c * num_buckets / num_clusters >= bucket.
    return static_cast<size_t>(
        div_round_up(static_cast<uint64_t>(bucket) * num_clusters_, uint64_t{num_buckets()})
    );
}

Collector::Mark Collector::mark() const {
    assert(staged_records_ == 0);
    Mark mark;
    mark.bucket_lengths = bucket_lengths_;
    mark.cluster_counts = cluster_counts_;
    return mark;
}

void Collector::rollback(const Mark& mark) noexcept {
    // Fixed vector sizes let rollback restore counts without allocating.
    assert(mark.bucket_lengths.size() == bucket_lengths_.size());
    assert(mark.cluster_counts.size() == cluster_counts_.size());
    std::copy(
        mark.bucket_lengths.begin(), mark.bucket_lengths.end(), bucket_lengths_.begin()
    );
    std::copy(
        mark.cluster_counts.begin(), mark.cluster_counts.end(), cluster_counts_.begin()
    );
    free_stage();
    if (scratch_dir_.empty()) {
        return;
    }
    for (size_t bucket = 0; bucket < num_buckets(); ++bucket) {
        try {
            // Buckets without records may have no file.
            std::error_code ignored;
            std::filesystem::resize_file(
                io_impl::filesystem_path(bucket_path(bucket)),
                bucket_lengths_[bucket],
                ignored
            );
        } catch (...) {  // NOLINT(bugprone-empty-catch): reads stop at the length.
        }
    }
}

void Collector::set_stage_bytes(size_t stage_bytes) {
    assert(staged_records_ == 0);
    stage_bytes_ = stage_bytes;
}

void Collector::append(const char* records, size_t num_records, size_t num_threads) {
    for (size_t i = 0; i < num_records; ++i) {
        const uint32_t cluster_id = KeptRecord::cluster_id(records + (i * record_bytes_));
        assert(cluster_id < num_clusters_);
        ++cluster_counts_[cluster_id];
    }
    if (!budgeted()) {
        append_to_memory(records, num_records);
        return;
    }

    // Without a stage size, the stage takes this append whole.
    const size_t stage_records =
        stage_bytes_ == 0 ? num_records : std::max<size_t>(1, stage_bytes_ / record_bytes_);
    if (stage_ == nullptr || stage_records_ != stage_records) {
        assert(staged_records_ == 0);
        free_stage();
        const size_t bytes = stage_records * record_bytes_;
        stage_.reset(new char[bytes]);
        sorted_stage_.reset(new char[bytes]);
        stage_records_ = stage_records;
    }
    size_t appended = 0;
    while (appended < num_records) {
        const size_t count =
            std::min(num_records - appended, stage_records_ - staged_records_);
        std::memcpy(
            stage_.get() + (staged_records_ * record_bytes_),
            records + (appended * record_bytes_),
            count * record_bytes_
        );
        staged_records_ += count;
        appended += count;
        if (staged_records_ == stage_records_) {
            flush_stage(num_threads);
        }
    }
}

void Collector::append_to_memory(const char* records, size_t num_records) {
    // Grow all buckets before publishing any lengths so allocation failure is reversible.
    std::vector<uint64_t> ends(bucket_lengths_);
    for (size_t i = 0; i < num_records; ++i) {
        ends[bucket_of(KeptRecord::cluster_id(records + (i * record_bytes_)))] +=
            record_bytes_;
    }
    for (size_t bucket = 0; bucket < ends.size(); ++bucket) {
        MemoryBucket& memory = memory_buckets_[bucket];
        if (ends[bucket] <= memory.capacity) {
            continue;
        }
        const uint64_t capacity =
            std::max(ends[bucket], memory.capacity + memory.capacity / 2);
        std::unique_ptr<char[]> data(new char[capacity]);
        if (bucket_lengths_[bucket] != 0) {
            std::memcpy(data.get(), memory.data.get(), bucket_lengths_[bucket]);
        }
        memory.data = std::move(data);
        memory.capacity = capacity;
    }
    std::copy(bucket_lengths_.begin(), bucket_lengths_.end(), ends.begin());
    for (size_t i = 0; i < num_records; ++i) {
        const char* record = records + (i * record_bytes_);
        const size_t bucket = bucket_of(KeptRecord::cluster_id(record));
        std::memcpy(
            memory_buckets_[bucket].data.get() + ends[bucket], record, record_bytes_
        );
        ends[bucket] += record_bytes_;
    }
    std::copy(ends.begin(), ends.end(), bucket_lengths_.begin());
}

void Collector::flush(size_t num_threads) {
    if (budgeted()) {
        flush_stage(num_threads);
    }
    free_stage();
}

void Collector::flush_stage(size_t num_threads) {
    if (staged_records_ == 0) {
        return;
    }
    // A stable counting sort of the stage by bucket, then one write per bucket.
    std::vector<uint64_t> added(num_buckets(), 0);
    for (size_t i = 0; i < staged_records_; ++i) {
        added[bucket_of(KeptRecord::cluster_id(stage_.get() + (i * record_bytes_)))] +=
            record_bytes_;
    }
    std::vector<uint64_t> starts(num_buckets());
    const std::vector<size_t> touched = bucket_starts(added, starts);
    std::vector<uint64_t> cursors(starts);
    for (size_t i = 0; i < staged_records_; ++i) {
        const char* record = stage_.get() + (i * record_bytes_);
        uint64_t& cursor = cursors[bucket_of(KeptRecord::cluster_id(record))];
        std::memcpy(sorted_stage_.get() + cursor, record, record_bytes_);
        cursor += record_bytes_;
    }

    ensure_scratch_directory();
    const size_t num_workers = std::min(resolve_num_threads(num_threads), touched.size());
    index_detail::omp_for_dynamic(touched.size(), num_workers, [&](size_t i, size_t) {
        const size_t bucket = touched[i];
        write_scratch(
            bucket_path(bucket),
            0,
            sorted_stage_.get() + starts[bucket],
            static_cast<size_t>(added[bucket]),
            bucket_lengths_[bucket]
        );
    });
    for (const size_t bucket : touched) {
        bucket_lengths_[bucket] += added[bucket];
    }
    staged_records_ = 0;
}

void Collector::free_stage() noexcept {
    stage_.reset();
    sorted_stage_.reset();
    stage_records_ = 0;
    staged_records_ = 0;
}

void Collector::ensure_scratch_directory() {
    if (!scratch_dir_.empty()) {
        return;
    }
    std::string name =
        (io_impl::filesystem_path(*scratch_parent_) / "rabitqlib-ivf-ssd-XXXXXX").string();
    if (::mkdtemp(name.data()) == nullptr) {
        const int error = errno;
        throw std::runtime_error(
            "IVF-SSD cannot create a scratch directory in " + *scratch_parent_ + ": " +
            std::generic_category().message(error)
        );
    }
    // A move allocates nothing, so the new directory is recorded for removal.
    scratch_dir_ = std::move(name);
}

std::string Collector::bucket_path(size_t bucket) const {
    return scratch_dir_ + "/bucket-" + std::to_string(bucket) + ".rec";
}

std::string Collector::part_path(size_t part) const {
    return scratch_dir_ + "/bucket-" + std::to_string(parts_bucket_) + "-part-" +
           std::to_string(part) + ".rec";
}

void Collector::read_bucket(size_t bucket, uint64_t offset, size_t size, char* out) const {
    assert(budgeted() && offset + size <= bucket_lengths_[bucket]);
    if (size == 0) {
        return;
    }
    read_scratch(bucket_path(bucket), offset, size, out);
}

const char* Collector::memory_bucket(size_t bucket) const {
    return budgeted() ? nullptr : memory_buckets_[bucket].data.get();
}

void Collector::release_bucket(size_t bucket) noexcept {
    assert(budgeted() && !scratch_dir_.empty());
    bucket_lengths_[bucket] = 0;
    try {
        remove_file(bucket_path(bucket));
    } catch (...) {  // NOLINT(bugprone-empty-catch): the directory goes with the index.
    }
}

void Collector::split_bucket(
    size_t bucket,
    const std::vector<size_t>& range_ends,
    uint64_t buffer_bytes,
    size_t num_threads
) {
    // plan_save made the ranges: increasing, ending at the bucket's end.
    assert(budgeted() && !range_ends.empty());
    const size_t first = first_cluster(bucket);
    const size_t end = first_cluster(bucket + 1);
    assert(range_ends.front() > first && range_ends.back() == end);

    const size_t num_parts = range_ends.size();
    std::vector<size_t> part_of(end - first);
    size_t part = 0;
    for (size_t cluster = first; cluster < end; ++cluster) {
        while (cluster >= range_ends[part]) {
            ++part;
        }
        part_of[cluster - first] = part;
    }
    const uint64_t total = bucket_lengths_[bucket];
    const uint64_t chunk_records = std::min<uint64_t>(
        std::max<uint64_t>(1, (buffer_bytes / 2) / record_bytes_), total / record_bytes_
    );
    const size_t chunk_bytes = static_cast<size_t>(chunk_records * record_bytes_);
    std::unique_ptr<char[]> chunk(new char[std::max<size_t>(1, chunk_bytes)]);
    std::unique_ptr<char[]> sorted(new char[std::max<size_t>(1, chunk_bytes)]);
    std::vector<uint64_t> added(num_parts);
    std::vector<uint64_t> starts(num_parts);
    std::vector<uint64_t> cursors(num_parts);
    part_lengths_.assign(num_parts, 0);
    parts_bucket_ = bucket;

    for (uint64_t offset = 0; offset < total;) {
        const size_t bytes =
            static_cast<size_t>(std::min<uint64_t>(chunk_bytes, total - offset));
        read_bucket(bucket, offset, bytes, chunk.get());
        std::fill(added.begin(), added.end(), 0);
        for (size_t at = 0; at < bytes; at += record_bytes_) {
            const uint32_t cluster_id = KeptRecord::cluster_id(chunk.get() + at);
            assert(cluster_id >= first && cluster_id < end);
            added[part_of[cluster_id - first]] += record_bytes_;
        }
        const std::vector<size_t> touched = bucket_starts(added, starts);
        std::copy(starts.begin(), starts.end(), cursors.begin());
        for (size_t at = 0; at < bytes; at += record_bytes_) {
            const char* record = chunk.get() + at;
            uint64_t& cursor = cursors[part_of[KeptRecord::cluster_id(record) - first]];
            std::memcpy(sorted.get() + cursor, record, record_bytes_);
            cursor += record_bytes_;
        }
        const size_t num_workers =
            std::min(resolve_num_threads(num_threads), touched.size());
        index_detail::omp_for_dynamic(touched.size(), num_workers, [&](size_t i, size_t) {
            const size_t target = touched[i];
            write_scratch(
                part_path(target),
                part_lengths_[target] == 0 ? O_TRUNC : 0,
                sorted.get() + starts[target],
                static_cast<size_t>(added[target]),
                part_lengths_[target]
            );
        });
        for (const size_t target : touched) {
            part_lengths_[target] += added[target];
        }
        offset += bytes;
    }
}

void Collector::read_part(size_t part, char* out) const {
    if (part_lengths_[part] != 0) {
        read_scratch(part_path(part), 0, static_cast<size_t>(part_lengths_[part]), out);
    }
}

void Collector::release_part(size_t part) noexcept {
    part_lengths_[part] = 0;
    try {
        remove_file(part_path(part));
    } catch (...) {  // NOLINT(bugprone-empty-catch): the directory goes with the index.
    }
}

}  // namespace rabitqlib::ivf_ssd::detail
