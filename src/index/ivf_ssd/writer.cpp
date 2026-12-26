#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "../common/parallel_for.hpp"
#include "codec.hpp"
#include "collector.hpp"
#include "layout.hpp"
#include "rabitqlib/fastscan/data_layout.hpp"
#include "rabitqlib/fastscan/pack_codes.hpp"
#include "rabitqlib/utils/memory.hpp"
#include "rabitqlib/utils/tools.hpp"

namespace rabitqlib::ivf_ssd::detail {
namespace {

// Cache the sort key and ID to avoid repeated unaligned loads.
struct Member {
    double key;
    uint64_t id;
    const char* record;
};

static_assert(sizeof(const char*) + sizeof(Member) <= kOrderBytesPerRecord);

using PageBuffer = std::vector<char, memory::AlignedAllocator<char, kPageBytes>>;

// Reuse buffers across clusters, releasing members at each group boundary.
struct WorkerScratch {
    std::vector<Member> members;
    std::vector<uint8_t> prefix_codes;  // fastscan::kBatchSize rows of mem_dim / 8 bytes
    PageBuffer pages;                   // one write chunk
};

// One bucket or part of a bucket, covering clusters [first_cluster, end_cluster).
struct RecordSpan {
    const char* data;
    uint64_t bytes;
    size_t first_cluster;
    size_t end_cluster;
};

std::unique_ptr<char[]> record_buffer(uint64_t bytes) {
    return std::unique_ptr<char[]>(new char[std::max<uint64_t>(1, bytes)]);
}

bool covers_whole_buckets(const Collector& collector, const SavePlan::Group& group) {
    return collector.first_cluster(collector.bucket_of(group.first_cluster)) ==
               group.first_cluster &&
           collector.first_cluster(collector.bucket_of(group.end_cluster - 1) + 1) ==
               group.end_cluster;
}

// Build the in-memory lists and companion pages one group at a time.
class ListBuilder {
   public:
    ListBuilder(
        const Layout& layout,
        const ClusterTable& clusters,
        unsigned id_bits,
        const PageWrite& write_pages,
        size_t num_workers
    )
        : layout_(layout)
        , clusters_(clusters)
        , kept_(layout)
        , write_pages_(write_pages)
        , units_per_chunk_(std::max<size_t>(1, kWriteChunkPages / layout.pages_per_read))
        , digests_(clusters.num_clusters(), kFnvOffsetBasis)
        , scratch_(num_workers) {
        built_.codes.resize(static_cast<size_t>(clusters.code_bytes));
        built_.ids = IdArray(id_bits, static_cast<size_t>(clusters.num_points));
        uint64_t largest = 0;
        for (const uint64_t size : clusters.sizes) {
            largest = std::max(largest, size);
        }
        const uint64_t units = div_round_up(largest, layout.records_per_read);
        const size_t chunk_bytes =
            static_cast<size_t>(std::min<uint64_t>(units_per_chunk_, units)) *
            layout.read_bytes;
        for (WorkerScratch& scratch : scratch_) {
            scratch.prefix_codes.resize(fastscan::kBatchSize * kept_.prefix_bytes());
            scratch.pages.resize(chunk_bytes);
        }
    }

    // Order, pack and write clusters [first, end), whose records are in `spans`.
    void build_group(size_t first, size_t end, const std::vector<RecordSpan>& spans) {
        const size_t num_group_clusters = end - first;
        std::vector<uint64_t> starts(num_group_clusters + 1, 0);
        for (size_t i = 0; i < num_group_clusters; ++i) {
            starts[i + 1] = starts[i] + clusters_.sizes[first + i];
        }
        // Spans cover disjoint clusters. Each worker can advance its own cursors
        // while preserving insertion order.
        std::vector<const char*> records(static_cast<size_t>(starts.back()));
        std::vector<uint64_t> cursors(starts.begin(), starts.end() - 1);
        index_detail::omp_for_dynamic(
            spans.size(),
            std::max<size_t>(1, std::min(scratch_.size(), spans.size())),
            [&](size_t s, size_t) {
                const RecordSpan& span = spans[s];
                for (uint64_t at = 0; at < span.bytes; at += kept_.bytes()) {
                    const char* record = span.data + at;
                    const uint32_t cluster_id = KeptRecord::cluster_id(record);
                    assert(
                        cluster_id >= span.first_cluster && cluster_id < span.end_cluster
                    );
                    assert(cluster_id >= first && cluster_id < end);
                    uint64_t& cursor = cursors[cluster_id - first];
                    assert(cursor < starts[cluster_id - first + 1]);
                    records[cursor++] = record;
                }
            }
        );
        assert(std::equal(cursors.begin(), cursors.end(), starts.begin() + 1));

        const size_t num_workers = std::min(scratch_.size(), num_group_clusters);
        index_detail::omp_for_dynamic(
            num_group_clusters, num_workers, [&](size_t i, size_t worker) {
                build_cluster(first + i, records.data() + starts[i], scratch_[worker]);
            }
        );
        // The memory budget covers only one group's sort buffers.
        for (WorkerScratch& scratch : scratch_) {
            std::vector<Member>().swap(scratch.members);
        }
    }

    // Combine cluster digests in cluster order, independent of worker scheduling.
    BuiltLists finish(uint64_t fingerprint) {
        uint64_t hash = fnv1a_u64(fingerprint, kFnvOffsetBasis);
        hash = fnv1a_u64(clusters_.num_points, hash);
        hash = fnv1a_u64(clusters_.num_clusters(), hash);
        hash = fnv1a_u64(layout_.mem_dim, hash);
        hash = fnv1a_u32(layout_.code_bits(), hash);
        hash =
            fnv1a_u32(layout_.raw() ? static_cast<uint32_t>(*layout_.raw_type) : 0, hash);
        for (const uint64_t digest : digests_) {
            hash = fnv1a_u64(digest, hash);
        }
        built_.build_id = hash;
        return std::move(built_);
    }

   private:
    void build_cluster(size_t cluster, const char* const* records, WorkerScratch& scratch) {
        const uint64_t num_members = clusters_.sizes[cluster];
        if (num_members == 0) {
            return;
        }
        std::vector<Member>& members = scratch.members;
        members.resize(static_cast<size_t>(num_members));
        for (size_t i = 0; i < members.size(); ++i) {
            const char* record = records[i];
            members[i] = {KeptRecord::order_key(record), KeptRecord::id(record), record};
            assert(built_.ids.bits() == 64 || (members[i].id >> 32) == 0);
        }
        std::sort(members.begin(), members.end(), [](const Member& a, const Member& b) {
            return member_precedes(a.key, a.id, b.key, b.id);
        });

        // FastScan blocks over mem_dim: codes packed per 32 members, factors per lane.
        char* blocks = built_.codes.data() + clusters_.code_offsets[cluster];
        const uint64_t cluster_blocks = num_blocks(num_members);
        const size_t prefix_bytes = kept_.prefix_bytes();
        for (uint64_t block = 0; block < cluster_blocks; ++block) {
            const size_t first = static_cast<size_t>(block * fastscan::kBatchSize);
            const size_t batch_size =
                std::min(fastscan::kBatchSize, members.size() - first);
            char* batch_data = blocks + (block * layout_.batch_bytes);
            // A short last block keeps no stale bytes in its unused lanes.
            if (batch_size < fastscan::kBatchSize) {
                std::memset(batch_data, 0, layout_.batch_bytes);
            }
            BatchDataMap<float> batch(batch_data, layout_.mem_dim);
            for (size_t i = 0; i < batch_size; ++i) {
                const char* record = members[first + i].record;
                std::memcpy(
                    scratch.prefix_codes.data() + (i * prefix_bytes),
                    KeptRecord::prefix_code(record),
                    prefix_bytes
                );
                const PrefixFactors factors = kept_.factors(record);
                batch.f_add()[i] = factors.add;
                batch.f_rescale()[i] = factors.rescale;
                batch.f_error()[i] = factors.error;
            }
            fastscan::pack_codes(
                layout_.mem_dim, scratch.prefix_codes.data(), batch_size, batch.bin_code()
            );
        }
        uint64_t digest =
            fnv1a(blocks, static_cast<size_t>(cluster_blocks * layout_.batch_bytes));

        const size_t id_offset = static_cast<size_t>(clusters_.id_offsets[cluster]);
        for (size_t i = 0; i < members.size(); ++i) {
            built_.ids.set(id_offset + i, members[i].id);
        }
        const size_t id_bytes = built_.ids.bits() / 8;
        digest = fnv1a(
            built_.ids.byte_data() + (id_offset * id_bytes),
            members.size() * id_bytes,
            digest
        );

        digest = write_records(cluster, members, scratch.pages.data(), digest);
        digests_[cluster] = digest;
    }

    // Write complete read units. The digest includes the zero padding.
    uint64_t write_records(
        size_t cluster, const std::vector<Member>& members, char* chunk, uint64_t digest
    ) const {
        const size_t records_per_read = layout_.records_per_read;
        const uint64_t units = div_round_up(members.size(), records_per_read);
        for (uint64_t unit = 0; unit < units; unit += units_per_chunk_) {
            const size_t chunk_units =
                static_cast<size_t>(std::min<uint64_t>(units_per_chunk_, units - unit));
            const size_t chunk_bytes = chunk_units * layout_.read_bytes;
            std::memset(chunk, 0, chunk_bytes);
            for (size_t u = 0; u < chunk_units; ++u) {
                const size_t first = static_cast<size_t>((unit + u) * records_per_read);
                const size_t count = std::min(records_per_read, members.size() - first);
                char* out = chunk + (u * layout_.read_bytes);
                for (size_t r = 0; r < count; ++r) {
                    // Raw vectors keep their dim values; the rest of the record stays 0.
                    std::memcpy(
                        out + (r * layout_.record_bytes),
                        kept_.payload(members[first + r].record),
                        kept_.payload_bytes()
                    );
                }
            }
            write_pages_(
                chunk,
                chunk_bytes,
                page_offset(
                    clusters_.first_pages[cluster] + (unit * layout_.pages_per_read)
                )
            );
            digest = fnv1a(chunk, chunk_bytes, digest);
        }
        return digest;
    }

    const Layout& layout_;
    const ClusterTable& clusters_;
    const KeptRecord kept_;
    const PageWrite& write_pages_;
    const size_t units_per_chunk_;
    std::vector<uint64_t> digests_;
    std::vector<WorkerScratch> scratch_;
    BuiltLists built_;
};

// For [first_bucket, last_bucket], use consecutive slices of data or the collector's
// memory buckets when data is null.
std::vector<RecordSpan> bucket_spans(
    const Collector& collector, size_t first_bucket, size_t last_bucket, const char* data
) {
    std::vector<RecordSpan> spans;
    spans.reserve(last_bucket - first_bucket + 1);
    uint64_t offset = 0;
    for (size_t bucket = first_bucket; bucket <= last_bucket; ++bucket) {
        const uint64_t bytes = collector.bucket_bytes(bucket);
        const char* start =
            data == nullptr ? collector.memory_bucket(bucket) : data + offset;
        spans.push_back(
            {start,
             bytes,
             collector.first_cluster(bucket),
             collector.first_cluster(bucket + 1)}
        );
        offset += bytes;
    }
    return spans;
}

// Read the inclusive bucket range into one buffer in bucket order.
std::unique_ptr<char[]> load_buckets(
    const Collector& collector,
    size_t first_bucket,
    size_t last_bucket,
    uint64_t bytes,
    size_t num_workers
) {
    const size_t count = last_bucket - first_bucket + 1;
    std::vector<uint64_t> offsets(count + 1, 0);
    for (size_t i = 0; i < count; ++i) {
        offsets[i + 1] = offsets[i] + collector.bucket_bytes(first_bucket + i);
    }
    assert(offsets.back() == bytes);
    std::unique_ptr<char[]> buffer = record_buffer(bytes);
    index_detail::omp_for_dynamic(
        count, std::min(num_workers, count), [&](size_t i, size_t) {
            const size_t bucket = first_bucket + i;
            collector.read_bucket(
                bucket,
                0,
                static_cast<size_t>(collector.bucket_bytes(bucket)),
                buffer.get() + offsets[i]
            );
        }
    );
    return buffer;
}

}  // namespace

SavePlan plan_save(const Collector& collector, std::optional<uint64_t> group_bytes) {
    const std::vector<uint64_t>& counts = collector.cluster_counts();
    const size_t record_bytes = collector.record_bytes();
    const uint64_t limit = group_bytes.value_or(std::numeric_limits<uint64_t>::max());
    SavePlan plan;
    plan.group_bytes = limit;
    for (size_t cluster = 0; cluster < collector.num_clusters(); ++cluster) {
        const uint64_t bytes = counts[cluster] * record_bytes;
        if (bytes > limit) {
            throw std::invalid_argument(
                "memory_budget_bytes cannot hold cluster " + std::to_string(cluster) +
                " of " + std::to_string(counts[cluster]) +
                " points at save: " + std::to_string(bytes) + " bytes needed, " +
                std::to_string(limit) + " usable"
            );
        }
    }

    // Keep consecutive buckets together when possible. Split only at cluster boundaries.
    std::optional<SavePlan::Group> current;
    for (size_t bucket = 0; bucket < collector.num_buckets(); ++bucket) {
        const size_t first = collector.first_cluster(bucket);
        const size_t end = collector.first_cluster(bucket + 1);
        const uint64_t bytes = collector.bucket_bytes(bucket);
        if (bytes > limit) {
            if (current.has_value()) {
                plan.groups.push_back(*current);
                current.reset();
            }
            SavePlan::Group part{first, first, 0, bytes};
            for (size_t cluster = first; cluster < end; ++cluster) {
                const uint64_t cluster_bytes = counts[cluster] * record_bytes;
                if (part.record_bytes + cluster_bytes > limit) {
                    part.end_cluster = cluster;
                    plan.groups.push_back(part);
                    part = {cluster, cluster, 0};
                }
                part.record_bytes += cluster_bytes;
            }
            part.end_cluster = end;
            plan.groups.push_back(part);
            continue;
        }
        if (current.has_value() && current->record_bytes + bytes <= limit) {
            current->end_cluster = end;
            current->record_bytes += bytes;
            continue;
        }
        if (current.has_value()) {
            plan.groups.push_back(*current);
        }
        current = SavePlan::Group{first, end, bytes};
    }
    if (current.has_value()) {
        plan.groups.push_back(*current);
    }
    return plan;
}

uint64_t space_needed(
    const ClusterTable& clusters,
    const SavePlan& plan,
    uint64_t main_bytes,
    bool frees_scratch
) {
    const uint64_t total = checked_add(companion_bytes(clusters), main_bytes);
    if (!frees_scratch) {
        return total;
    }
    uint64_t needed = 0;
    uint64_t written = 0;
    uint64_t copied = 0;
    uint64_t freed = 0;
    const auto add_peak = [&] {
        const uint64_t used = written + copied;
        needed = std::max(needed, used - std::min(used, freed));
    };
    uint64_t split_bytes = 0;  // size of the last split bucket
    uint64_t split_left = 0;   // bytes of its parts not yet released
    for (const SavePlan::Group& group : plan.groups) {
        if (group.split_bytes != 0) {
            split_bytes = group.split_bytes;
            split_left = split_bytes;
            copied += split_bytes;
            add_peak();
        }
        written = group.end_cluster == clusters.num_clusters()
                      ? companion_bytes(clusters)
                      : page_offset(clusters.first_pages[group.end_cluster]);
        add_peak();
        freed += group.record_bytes;
        if (split_left != 0) {
            split_left -= group.record_bytes;
            // The bucket itself is deleted after its last part.
            freed += split_left == 0 ? split_bytes : 0;
        }
    }
    written = total;
    add_peak();
    return needed;
}

BuiltLists build_lists(
    const Layout& layout,
    const ClusterTable& clusters,
    const SavePlan& plan,
    unsigned id_bits,
    uint64_t fingerprint,
    Collector& collector,
    const PageWrite& write_pages,
    size_t num_threads
) {
    const size_t num_workers =
        std::min(resolve_num_threads(num_threads), clusters.num_clusters());
    ListBuilder builder(layout, clusters, id_bits, write_pages, num_workers);

    const std::vector<SavePlan::Group>& groups = plan.groups;
    size_t index = 0;
    while (index < groups.size()) {
        const SavePlan::Group& group = groups[index];
        const size_t first_bucket = collector.bucket_of(group.first_cluster);
        const size_t last_bucket = collector.bucket_of(group.end_cluster - 1);
        if (!collector.budgeted()) {
            builder.build_group(
                group.first_cluster,
                group.end_cluster,
                bucket_spans(collector, first_bucket, last_bucket, nullptr)
            );
            ++index;
            continue;
        }
        if (covers_whole_buckets(collector, group)) {
            const std::unique_ptr<char[]> records = load_buckets(
                collector, first_bucket, last_bucket, group.record_bytes, num_workers
            );
            builder.build_group(
                group.first_cluster,
                group.end_cluster,
                bucket_spans(collector, first_bucket, last_bucket, records.get())
            );
            for (size_t bucket = first_bucket; bucket <= last_bucket; ++bucket) {
                collector.release_bucket(bucket);
            }
            ++index;
            continue;
        }

        // Split this oversized bucket once, then load and release one part per group.
        assert(group.first_cluster == collector.first_cluster(first_bucket));
        const size_t bucket_end = collector.first_cluster(first_bucket + 1);
        std::vector<size_t> range_ends;
        size_t stop = index;
        while (range_ends.empty() || range_ends.back() != bucket_end) {
            assert(
                stop < groups.size() &&
                collector.bucket_of(groups[stop].end_cluster - 1) == first_bucket
            );
            range_ends.push_back(groups[stop].end_cluster);
            ++stop;
        }
        collector.split_bucket(first_bucket, range_ends, plan.group_bytes, num_workers);
        for (size_t part = 0; part < range_ends.size(); ++part) {
            const SavePlan::Group& piece = groups[index + part];
            const uint64_t bytes = collector.part_bytes(part);
            const std::unique_ptr<char[]> records = record_buffer(bytes);
            collector.read_part(part, records.get());
            builder.build_group(
                piece.first_cluster,
                piece.end_cluster,
                {{records.get(), bytes, piece.first_cluster, piece.end_cluster}}
            );
            collector.release_part(part);
        }
        collector.release_bucket(first_bucket);
        index = stop;
    }
    return builder.finish(fingerprint);
}

}  // namespace rabitqlib::ivf_ssd::detail
