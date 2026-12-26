#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <functional>
#include <limits>
#include <mutex>
#include <numeric>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "ivf_ssd/codec.hpp"
#include "ivf_ssd/collector.hpp"
#include "ivf_ssd/engine.hpp"
#include "ivf_ssd/layout.hpp"
#include "ivf_ssd_test_access.hpp"
#include "ivf_ssd_test_data.hpp"
#include "rabitqlib/core/encoder.hpp"
#include "rabitqlib/fastscan/data_layout.hpp"
#include "rabitqlib/fastscan/pack_codes.hpp"
#include "rabitqlib/index/training.hpp"

namespace rabitqlib::ivf_ssd::detail {
namespace {

constexpr uint64_t kFingerprint = 0x0123456789abcdefULL;

// Include staged records that have yet to reach disk.
uint64_t total_records(const Collector& collector) {
    const std::vector<uint64_t>& counts = collector.cluster_counts();
    return std::accumulate(counts.begin(), counts.end(), uint64_t{0});
}

using rabitq_test::directory_entries;
using rabitq_test::ScratchParent;

std::string scratch_directory(const ScratchParent& parent) {
    const std::vector<std::string> entries = directory_entries(parent.path());
    EXPECT_EQ(entries.size(), 1U);
    return (std::filesystem::path(parent.path()) / entries.at(0)).string();
}

// Row numbers double as point IDs.
struct Records {
    Layout layout;
    size_t record_bytes = 0;
    std::vector<char> bytes;

    [[nodiscard]] size_t size() const { return bytes.size() / record_bytes; }
    [[nodiscard]] const char* record(size_t row) const {
        return bytes.data() + (row * record_bytes);
    }
    [[nodiscard]] char* record(size_t row) { return bytes.data() + (row * record_bytes); }
};

// Cluster IDs with sizes[c] rows of cluster c, in shuffled order.
std::vector<uint32_t> shuffled_assignments(
    const std::vector<size_t>& sizes, uint32_t seed
) {
    std::vector<uint32_t> assignments;
    for (size_t cluster = 0; cluster < sizes.size(); ++cluster) {
        assignments.insert(
            assignments.end(), sizes[cluster], static_cast<uint32_t>(cluster)
        );
    }
    std::mt19937 rng(seed);
    std::shuffle(assignments.begin(), assignments.end(), rng);
    return assignments;
}

Records encode_points(
    const Layout& layout,
    MetricType metric,
    size_t num_clusters,
    const std::vector<uint32_t>& assignments,
    uint32_t seed
) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> normal(0.0F, 1.0F);
    std::uniform_int_distribution<int> byte(0, 255);
    const bool uint8_points = layout.raw_type == RawType::Uint8;
    std::vector<float> centers(num_clusters * layout.dim);
    for (float& value : centers) {
        value = uint8_points ? 128.0F + (40.0F * normal(rng)) : normal(rng);
    }
    std::vector<float> rotated_centers(num_clusters * layout.padded_dim);
    for (float& value : rotated_centers) {
        value = 0.5F * normal(rng);
    }

    Records records;
    records.layout = layout;
    records.record_bytes = KeptRecord(layout).bytes();
    records.bytes.resize(assignments.size() * records.record_bytes);
    PointEncoder encoder(layout, metric, quant::RabitqConfig{});
    std::vector<float> point(layout.dim);
    std::vector<uint8_t> point8(layout.dim);
    std::vector<float> rotated(layout.padded_dim);
    for (size_t row = 0; row < assignments.size(); ++row) {
        const uint32_t cluster = assignments[row];
        const float* center = centers.data() + (cluster * layout.dim);
        const float* rotated_center =
            rotated_centers.data() + (cluster * layout.padded_dim);
        for (size_t d = 0; d < layout.dim; ++d) {
            point8[d] = static_cast<uint8_t>(byte(rng));
            point[d] = center[d] + normal(rng);
        }
        for (size_t d = 0; d < layout.padded_dim; ++d) {
            rotated[d] = rotated_center[d] + normal(rng);
        }
        if (uint8_points) {
            encoder.encode(
                point8.data(),
                rotated.data(),
                center,
                rotated_center,
                cluster,
                row,
                records.record(row)
            );
        } else {
            encoder.encode(
                point.data(),
                rotated.data(),
                center,
                rotated_center,
                cluster,
                row,
                records.record(row)
            );
        }
    }
    return records;
}

// A single add may span multiple appends and ends with one flush.
void add_rows(
    Collector& collector,
    const Records& records,
    size_t first,
    size_t count,
    size_t piece,
    size_t num_threads
) {
    for (size_t done = 0; done < count;) {
        const size_t rows = std::min(piece, count - done);
        collector.append(records.record(first + done), rows, num_threads);
        done += rows;
    }
    collector.flush(num_threads);
}

void add_all(Collector& collector, const Records& records, size_t num_threads = 1) {
    add_rows(collector, records, 0, records.size(), records.size(), num_threads);
}

// Compute the build ID independently of the production hash helper.
class Fnv {
   public:
    void add(const void* data, size_t size) {
        const auto* bytes = static_cast<const unsigned char*>(data);
        for (size_t i = 0; i < size; ++i) {
            hash_ = (hash_ ^ bytes[i]) * 1099511628211ULL;
        }
    }
    void add_le(uint64_t value, size_t bytes) {
        for (size_t i = 0; i < bytes; ++i) {
            const auto byte = static_cast<unsigned char>(value >> (8 * i));
            add(&byte, 1);
        }
    }
    [[nodiscard]] uint64_t value() const { return hash_; }

   private:
    uint64_t hash_ = 1469598103934665603ULL;
};

// Reference lists built independently of the writer.
struct Lists {
    std::vector<char> codes;
    std::vector<uint64_t> ids;
    std::vector<char> companion;  // the header page left zero
    uint64_t build_id = 0;
};

Lists expected_lists(
    const Records& records,
    const ClusterTable& table,
    unsigned id_bits,
    uint64_t fingerprint
) {
    const Layout& layout = records.layout;
    const KeptRecord kept(layout);
    Lists lists;
    lists.codes.assign(table.code_bytes, 0);
    lists.companion.assign(companion_bytes(table), 0);
    std::vector<uint64_t> digests;
    std::vector<uint8_t> prefix(32 * kept.prefix_bytes());
    for (size_t cluster = 0; cluster < table.num_clusters(); ++cluster) {
        std::vector<const char*> members;
        for (size_t row = 0; row < records.size(); ++row) {
            if (KeptRecord::cluster_id(records.record(row)) == cluster) {
                members.push_back(records.record(row));
            }
        }
        std::stable_sort(members.begin(), members.end(), [](const char* a, const char* b) {
            return member_precedes(
                KeptRecord::order_key(a),
                KeptRecord::id(a),
                KeptRecord::order_key(b),
                KeptRecord::id(b)
            );
        });
        EXPECT_EQ(members.size(), table.sizes[cluster]);

        char* blocks = lists.codes.data() + table.code_offsets[cluster];
        for (size_t first = 0; first < members.size(); first += 32) {
            const size_t count = std::min<size_t>(32, members.size() - first);
            BatchDataMap<float> batch(
                blocks + ((first / 32) * layout.batch_bytes), layout.mem_dim
            );
            for (size_t i = 0; i < count; ++i) {
                std::memcpy(
                    prefix.data() + (i * kept.prefix_bytes()),
                    KeptRecord::prefix_code(members[first + i]),
                    kept.prefix_bytes()
                );
                const PrefixFactors factors = kept.factors(members[first + i]);
                batch.f_add()[i] = factors.add;
                batch.f_rescale()[i] = factors.rescale;
                batch.f_error()[i] = factors.error;
            }
            fastscan::pack_codes(layout.mem_dim, prefix.data(), count, batch.bin_code());
        }
        Fnv digest;
        digest.add(blocks, num_blocks(members.size()) * layout.batch_bytes);
        for (size_t r = 0; r < members.size(); ++r) {
            lists.ids.push_back(KeptRecord::id(members[r]));
            digest.add_le(lists.ids.back(), id_bits / 8);
            std::memcpy(
                lists.companion.data() + record_offset(layout, table, cluster, r),
                kept.payload(members[r]),
                kept.payload_bytes()
            );
        }
        if (!members.empty()) {
            const size_t units =
                (members.size() + layout.records_per_read - 1) / layout.records_per_read;
            digest.add(
                lists.companion.data() + page_offset(table.first_pages[cluster]),
                units * layout.read_bytes
            );
        }
        digests.push_back(digest.value());
    }
    Fnv build_id;
    build_id.add_le(fingerprint, 8);
    build_id.add_le(table.num_points, 8);
    build_id.add_le(table.num_clusters(), 8);
    build_id.add_le(layout.mem_dim, 8);
    build_id.add_le(layout.code_bits(), 4);
    build_id.add_le(layout.raw() ? static_cast<uint32_t>(*layout.raw_type) : 0, 4);
    for (const uint64_t digest : digests) {
        build_id.add_le(digest, 8);
    }
    lists.build_id = build_id.value();
    return lists;
}

// A companion in memory that checks every write against the PageWrite contract.
class CompanionSink {
   public:
    CompanionSink(const Layout& layout, const ClusterTable& table)
        : bytes_(companion_bytes(table), 0)
        , page_writes_(table.data_pages, 0)
        , max_pages_(std::max(kWriteChunkPages, layout.pages_per_read)) {}

    [[nodiscard]] PageWrite writer() {
        return [this](const char* data, size_t size, uint64_t offset) {
            write(data, size, offset);
        };
    }

    void write(const char* data, size_t size, uint64_t offset) {
        const std::lock_guard<std::mutex> lock(mutex_);
        if (reinterpret_cast<uintptr_t>(data) % kPageBytes != 0 || size == 0 ||
            size % kPageBytes != 0 || offset % kPageBytes != 0 || offset < kPageBytes ||
            offset + size > bytes_.size() || size / kPageBytes > max_pages_) {
            problems_.push_back(
                "write of " + std::to_string(size) + " bytes at " + std::to_string(offset)
            );
            return;
        }
        std::memcpy(bytes_.data() + offset, data, size);
        for (uint64_t page = offset / kPageBytes - 1;
             page < (offset + size) / kPageBytes - 1;
             ++page) {
            ++page_writes_[page];
        }
    }

    // No write broke the contract and every data page was written once.
    void expect_complete() const {
        EXPECT_TRUE(problems_.empty()) << problems_.front();
        for (size_t page = 0; page < page_writes_.size(); ++page) {
            ASSERT_EQ(page_writes_[page], 1U) << "data page " << page;
        }
    }

    [[nodiscard]] const std::vector<char>& bytes() const { return bytes_; }

   private:
    std::mutex mutex_;
    std::vector<char> bytes_;
    std::vector<unsigned> page_writes_;
    size_t max_pages_;
    std::vector<std::string> problems_;
};

struct Built {
    BuiltLists lists;
    std::vector<char> companion;
};

ClusterTable table_of(const Collector& collector, const Layout& layout) {
    return make_cluster_table(
        layout, collector.cluster_counts().data(), collector.num_clusters()
    );
}

Built build(
    Collector& collector,
    const Layout& layout,
    std::optional<uint64_t> group_bytes,
    unsigned id_bits,
    size_t num_threads
) {
    const ClusterTable table = table_of(collector, layout);
    const SavePlan plan = plan_save(collector, group_bytes);
    CompanionSink sink(layout, table);
    Built built;
    built.lists = build_lists(
        layout, table, plan, id_bits, kFingerprint, collector, sink.writer(), num_threads
    );
    sink.expect_complete();
    built.companion = sink.bytes();
    return built;
}

void expect_lists(const Built& actual, const Lists& expected) {
    EXPECT_TRUE(
        std::equal(
            actual.lists.codes.begin(),
            actual.lists.codes.end(),
            expected.codes.begin(),
            expected.codes.end()
        )
    );
    ASSERT_EQ(actual.lists.ids.size(), expected.ids.size());
    for (size_t i = 0; i < expected.ids.size(); ++i) {
        ASSERT_EQ(actual.lists.ids.get(i), expected.ids[i]) << "ID " << i;
    }
    EXPECT_TRUE(
        std::equal(
            actual.companion.begin(),
            actual.companion.end(),
            expected.companion.begin(),
            expected.companion.end()
        )
    );
    EXPECT_EQ(actual.lists.build_id, expected.build_id);
}

// A record whose only meaningful field is its cluster ID, for planning.
std::vector<char> bare_records(
    size_t record_bytes, const std::vector<uint32_t>& assignments
) {
    std::vector<char> bytes(assignments.size() * record_bytes, 0);
    for (size_t row = 0; row < assignments.size(); ++row) {
        std::memcpy(
            bytes.data() + (row * record_bytes), &assignments[row], sizeof(uint32_t)
        );
    }
    return bytes;
}

template <class Error>
void expect_error(const std::function<void()>& call, const std::string& message) {
    try {
        call();
        ADD_FAILURE() << "expected an exception: " << message;
    } catch (const Error& error) { EXPECT_EQ(error.what(), message); }
}

// Memory planning

// The page buffer of a save worker for records of at most one page: 1024 pages.
constexpr uint64_t kWorkerBytes = uint64_t{1024} * 4096;

TEST(IvfSsdBuildTest, BudgetShareFollowsTheBudgetFractions) {
    // 0.85 of 1 GiB usable; 4 workers reserve 4 MiB each.
    const BudgetShare share =
        share_budget(size_t{1} << 30, 100U << 20, 4, kWorkerBytes, 184, 128);
    EXPECT_EQ(share.usable_bytes, 912680550U);
    const uint64_t transient = 912680550U - (100U << 20) - (4U << 22);
    EXPECT_EQ(share.transient_bytes, transient);
    // An eighth of the transient memory for rotated rows and for each stage buffer.
    EXPECT_EQ(share.block_rows, (transient / 8) / (4 * 128));
    EXPECT_EQ(share.stage_bytes, transient / 8);
    // Each 184-byte record needs another 32 bytes for sorting.
    const double group_memory = 0.75 * static_cast<double>(transient);
    EXPECT_EQ(share.group_bytes, static_cast<uint64_t>(group_memory * 184.0 / 216.0));
    const uint64_t group_records = share.group_bytes / 184;
    EXPECT_LE(static_cast<double>(group_records * 216), group_memory);
    EXPECT_GT(static_cast<double>((group_records + 1) * 216), group_memory);
    // Workers without page buffers leave their share to the transient memory.
    EXPECT_EQ(
        share_budget(size_t{1} << 30, 100U << 20, 4, 0, 184, 128).transient_bytes,
        transient + (4U << 22)
    );

    // Large budgets cap the compute block at 128 MiB and the stage at 8 GiB.
    const BudgetShare large = share_budget(size_t{200} << 30, 0, 1, kWorkerBytes, 184, 128);
    EXPECT_EQ(large.block_rows, (size_t{128} << 20) / (4 * 128));
    EXPECT_EQ(large.stage_bytes, size_t{8} << 30);

    // The staging buffer must hold a full block even when raw records exceed row size.
    const BudgetShare raw =
        share_budget(size_t{1} << 30, 0, 1, kWorkerBytes, 4 * 1024 + 172, 1024);
    EXPECT_EQ(raw.stage_bytes, raw.block_rows * (4 * 1024 + 172));
    EXPECT_GT(raw.stage_bytes, raw.transient_bytes / 8);

    // A single 4096-float row exceeds the usual one-eighth share.
    const BudgetShare tiny = share_budget(5052123, 0, 1, kWorkerBytes, 64, 4096);
    EXPECT_EQ(tiny.transient_bytes, 100000U);
    EXPECT_EQ(tiny.block_rows, 1U);
    EXPECT_EQ(tiny.stage_bytes, 12500U);
}

TEST(IvfSsdBuildTest, BudgetTooSmallForTheResidentPartThrows) {
    // The resident index and one worker consume all 17,000,000 usable bytes.
    expect_error<std::invalid_argument>(
        [] {
            static_cast<void>(share_budget(20000000, 12805696, 1, kWorkerBytes, 184, 128));
        },
        "memory_budget_bytes cannot hold this index: 17000000 bytes needed, 17000000 "
        "usable"
    );
    const BudgetShare one = share_budget(20000000, 12805695, 1, kWorkerBytes, 184, 128);
    EXPECT_EQ(one.transient_bytes, 1U);
    EXPECT_EQ(one.block_rows, 1U);
    EXPECT_EQ(one.stage_bytes, 184U);
    expect_error<std::invalid_argument>(
        [] {
            static_cast<void>(share_budget(20000000, 12805695, 2, kWorkerBytes, 184, 128));
        },
        "memory_budget_bytes cannot hold this index: 21194303 bytes needed, 17000000 "
        "usable"
    );
}

TEST(IvfSsdBuildTest, SaveWorkersReserveTheirChunkBuffers) {
    // Records of at most one page.
    EXPECT_EQ(save_worker_bytes(make_layout(128, 128, 9, 64, std::nullopt)), kWorkerBytes);
    // Raw records of three pages: 341 read units.
    const Layout raw = make_layout(3000, 3008, 32, 64, RawType::Float32);
    ASSERT_EQ(raw.pages_per_read, 3U);
    EXPECT_EQ(save_worker_bytes(raw), 341U * 3 * 4096);
}

TEST(IvfSsdBuildTest, AddStagesAtMostItsOwnRecords) {
    // A budget without limit stages up to 8 GiB of records; each add stages its own.
    constexpr size_t kDim = 64;
    constexpr size_t kNumClusters = 4;
    const ScratchParent parent("ivf-ssd-build-stage");
    Settings settings;
    settings.dim = kDim;
    settings.num_clusters = kNumClusters;
    settings.routing = Routing::Flat;
    settings.mem_dim = kDim;
    settings.seed = 3;
    settings.memory_budget_bytes = std::numeric_limits<size_t>::max();
    settings.scratch_dir = parent.path();
    IvfSsd engine(settings);
    std::mt19937 rng(4);
    std::normal_distribution<float> normal(0.0F, 1.0F);
    std::vector<float> rows((kNumClusters + 10) * kDim);
    for (float& value : rows) {
        value = normal(rng);
    }
    engine.set_centroids(rows.data(), 1, default_training_parameters(METRIC_L2, 3));
    AddOptions options;
    options.num_threads = 1;
    for (const size_t count : {size_t{10}, size_t{3}}) {
        engine.add(rows.data() + (kNumClusters * kDim), count, options);
        const Collector* collector = IvfSsdTestAccess::collector(engine);
        ASSERT_NE(collector, nullptr);
        EXPECT_EQ(collector->stage_bytes(), count * collector->record_bytes()) << count;
    }
}

// Collector

TEST(IvfSsdBuildTest, BucketsHoldConsecutiveClusters) {
    for (const size_t num_clusters :
         {size_t{1}, size_t{7}, size_t{4096}, size_t{4097}, size_t{8197}, size_t{100000}}) {
        SCOPED_TRACE("num_clusters " + std::to_string(num_clusters));
        const Collector collector(num_clusters, 64, std::nullopt);
        const size_t num_buckets = std::min<size_t>(num_clusters, 4096);
        ASSERT_EQ(collector.num_buckets(), num_buckets);
        EXPECT_EQ(collector.first_cluster(0), 0U);
        EXPECT_EQ(collector.first_cluster(num_buckets), num_clusters);
        for (size_t bucket = 0; bucket < num_buckets; ++bucket) {
            const size_t first = collector.first_cluster(bucket);
            const size_t end = collector.first_cluster(bucket + 1);
            ASSERT_LT(first, end);
            ASSERT_EQ(collector.bucket_of(first), bucket);
            ASSERT_EQ(collector.bucket_of(end - 1), bucket);
            ASSERT_EQ(collector.bucket_of(first), first * num_buckets / num_clusters);
        }
    }
}

TEST(IvfSsdBuildTest, RecordsKeepTheirOrderInEveryBucket) {
    const Layout layout = make_layout(64, 64, 9, 64, std::nullopt);
    for (const size_t num_clusters : {size_t{7}, size_t{5000}}) {
        std::vector<uint32_t> assignments(600);
        std::mt19937 rng(static_cast<uint32_t>(num_clusters));
        std::uniform_int_distribution<uint32_t> cluster(
            0, static_cast<uint32_t>(num_clusters - 1)
        );
        for (uint32_t& value : assignments) {
            value = cluster(rng);
        }
        const Records records =
            encode_points(layout, METRIC_L2, num_clusters, assignments, 3);
        for (const bool files : {false, true}) {
            for (const size_t stage_records :
                 {size_t{0}, size_t{1}, size_t{7}, size_t{1000}}) {
                SCOPED_TRACE(
                    std::to_string(num_clusters) + " clusters, " +
                    (files ? "files" : "memory") + ", stage " +
                    std::to_string(stage_records)
                );
                const ScratchParent parent("ivf-ssd-build-order");
                Collector collector(
                    num_clusters,
                    records.record_bytes,
                    files ? std::optional<std::string>(parent.path()) : std::nullopt
                );
                EXPECT_EQ(collector.budgeted(), files);
                collector.set_stage_bytes(stage_records * records.record_bytes);
                // Two adds, each of appends of 50 rows.
                add_rows(collector, records, 0, 250, 50, 3);
                add_rows(collector, records, 250, 350, 50, 3);

                EXPECT_EQ(total_records(collector), 600U);
                std::vector<uint64_t> counts(num_clusters, 0);
                std::vector<std::vector<char>> expected(collector.num_buckets());
                for (size_t row = 0; row < records.size(); ++row) {
                    ++counts[assignments[row]];
                    std::vector<char>& bucket =
                        expected[collector.bucket_of(assignments[row])];
                    bucket.insert(
                        bucket.end(),
                        records.record(row),
                        records.record(row) + records.record_bytes
                    );
                }
                EXPECT_EQ(collector.cluster_counts(), counts);
                for (size_t bucket = 0; bucket < collector.num_buckets(); ++bucket) {
                    ASSERT_EQ(collector.bucket_bytes(bucket), expected[bucket].size());
                    std::vector<char> read(expected[bucket].size());
                    if (files) {
                        EXPECT_EQ(collector.memory_bucket(bucket), nullptr);
                        collector.read_bucket(bucket, 0, read.size(), read.data());
                    } else if (!read.empty()) {
                        std::memcpy(
                            read.data(), collector.memory_bucket(bucket), read.size()
                        );
                    }
                    ASSERT_EQ(read, expected[bucket]) << "bucket " << bucket;
                }
                // A part of a bucket from an offset.
                const size_t first_bucket = collector.bucket_of(assignments[0]);
                const std::vector<char>& whole = expected[first_bucket];
                if (files && whole.size() >= 2 * records.record_bytes) {
                    std::vector<char> part(records.record_bytes);
                    collector.read_bucket(
                        first_bucket, records.record_bytes, part.size(), part.data()
                    );
                    EXPECT_TRUE(
                        std::equal(
                            part.begin(),
                            part.end(),
                            whole.begin() +
                                static_cast<std::ptrdiff_t>(records.record_bytes)
                        )
                    );
                }
            }
        }
    }
}

TEST(IvfSsdBuildTest, FailedAddRollsBackToTheMark) {
    const Layout layout = make_layout(100, 128, 9, 64, std::nullopt);
    const std::vector<uint32_t> assignments =
        shuffled_assignments({40, 0, 25, 33, 2, 61, 7}, 11);
    const Records records = encode_points(layout, METRIC_L2, 7, assignments, 12);
    // Rolling back rows [60, 120) lets the next batch reuse their IDs.
    Records kept = records;
    kept.bytes.erase(
        kept.bytes.begin() + static_cast<std::ptrdiff_t>(60 * records.record_bytes),
        kept.bytes.begin() + static_cast<std::ptrdiff_t>(120 * records.record_bytes)
    );
    for (size_t row = 60; row < kept.size(); ++row) {
        const uint64_t id = row;
        std::memcpy(kept.record(row) + KeptRecord::kIdOffset, &id, sizeof(id));
    }
    for (const bool files : {false, true}) {
        SCOPED_TRACE(files ? "files" : "memory");
        const ScratchParent parent("ivf-ssd-build-rollback");
        Collector collector(
            7,
            records.record_bytes,
            files ? std::optional<std::string>(parent.path()) : std::nullopt
        );
        collector.set_stage_bytes(9 * records.record_bytes);
        add_rows(collector, records, 0, 60, 13, 2);
        const Collector::Mark mark = collector.mark();
        // Several stage flushes write past the lengths before the add fails.
        for (size_t row = 60; row < 120; row += 13) {
            collector.append(records.record(row), std::min<size_t>(13, 120 - row), 2);
        }
        collector.rollback(mark);
        EXPECT_EQ(total_records(collector), 60U);
        EXPECT_EQ(collector.cluster_counts(), mark.cluster_counts);
        for (size_t bucket = 0; bucket < collector.num_buckets(); ++bucket) {
            EXPECT_EQ(collector.bucket_bytes(bucket), mark.bucket_lengths[bucket]);
        }
        if (files) {
            // The rejected records take no space.
            uint64_t file_bytes = 0;
            for (const auto& entry :
                 std::filesystem::directory_iterator(collector.scratch_dir())) {
                file_bytes += entry.file_size();
            }
            EXPECT_EQ(file_bytes, 60 * records.record_bytes);
        }
        add_rows(collector, kept, 60, kept.size() - 60, 17, 2);

        const Built built = build(collector, layout, std::nullopt, 32, 2);
        expect_lists(
            built, expected_lists(kept, table_of(collector, layout), 32, kFingerprint)
        );
    }
}

TEST(IvfSsdBuildTest, ScratchDirectoryIsRemovedByDestruction) {
    const Layout layout = make_layout(64, 64, 9, 64, std::nullopt);
    const Records records =
        encode_points(layout, METRIC_L2, 3, shuffled_assignments({5, 6, 7}, 1), 2);
    const ScratchParent parent("ivf-ssd-build-scratch");
    {
        Collector collector(3, records.record_bytes, parent.path());
        // Nothing is created before the first flush that writes.
        EXPECT_TRUE(directory_entries(parent.path()).empty());
        collector.flush(1);
        EXPECT_TRUE(directory_entries(parent.path()).empty());

        add_all(collector, records);
        EXPECT_EQ(directory_entries(parent.path()).size(), 1U);
    }
    EXPECT_TRUE(directory_entries(parent.path()).empty());
}

// Planning save

TEST(IvfSsdBuildTest, PlanGroupsConsecutiveBucketsWithinTheGroupMemory) {
    const Layout layout = make_layout(64, 64, 9, 64, std::nullopt);
    const size_t record_bytes = KeptRecord(layout).bytes();
    // Bucket 0 holds 23 records across three clusters. Each group can hold only 12.
    constexpr size_t kNumClusters = 8197;
    std::vector<uint32_t> assignments;
    for (const auto& [cluster, count] : std::vector<std::pair<uint32_t, size_t>>{
             {0, 9}, {1, 2}, {2, 12}, {3, 5}, {5, 6}, {9, 11}, {4000, 3}, {8196, 2}}) {
        assignments.insert(assignments.end(), count, cluster);
    }
    const std::vector<char> bytes = bare_records(record_bytes, assignments);
    Collector collector(kNumClusters, record_bytes, std::nullopt);
    collector.append(bytes.data(), assignments.size(), 1);
    collector.flush(1);
    ASSERT_EQ(collector.first_cluster(1), 3U);

    const SavePlan whole = plan_save(collector, std::nullopt);
    ASSERT_EQ(whole.groups.size(), 1U);
    EXPECT_EQ(whole.groups[0].first_cluster, 0U);
    EXPECT_EQ(whole.groups[0].end_cluster, kNumClusters);
    EXPECT_EQ(whole.groups[0].record_bytes, assignments.size() * record_bytes);

    const uint64_t limit = 12 * record_bytes;
    const SavePlan plan = plan_save(collector, limit);
    EXPECT_EQ(plan.group_bytes, limit);
    // The plan splits bucket 0 at a cluster boundary and keeps the other buckets whole.
    ASSERT_EQ(plan.groups.size(), 5U);
    EXPECT_EQ(plan.groups[0].first_cluster, 0U);
    EXPECT_EQ(plan.groups[0].end_cluster, 2U);
    EXPECT_EQ(plan.groups[0].record_bytes, 11 * record_bytes);
    EXPECT_EQ(plan.groups[1].first_cluster, 2U);
    EXPECT_EQ(plan.groups[1].end_cluster, 3U);
    EXPECT_EQ(plan.groups[1].record_bytes, 12 * record_bytes);
    EXPECT_EQ(plan.groups[0].split_bytes, 23 * record_bytes);
    for (size_t g = 1; g < plan.groups.size(); ++g) {
        EXPECT_EQ(plan.groups[g].split_bytes, 0U);
    }
    EXPECT_EQ(plan.groups[2].end_cluster, 9U);
    EXPECT_EQ(
        plan.groups[3].end_cluster, collector.first_cluster(collector.bucket_of(4000))
    );
    size_t next = 0;
    for (const SavePlan::Group& group : plan.groups) {
        EXPECT_EQ(group.first_cluster, next);
        EXPECT_LT(group.first_cluster, group.end_cluster);
        EXPECT_LE(group.record_bytes, limit);
        uint64_t bytes = 0;
        for (size_t cluster = group.first_cluster; cluster < group.end_cluster; ++cluster) {
            bytes += collector.cluster_counts()[cluster] * record_bytes;
        }
        EXPECT_EQ(group.record_bytes, bytes);
        next = group.end_cluster;
    }
    EXPECT_EQ(next, kNumClusters);
    // Whole-bucket groups are maximal: the next bucket would not have fit.
    for (size_t g = 2; g + 1 < plan.groups.size(); ++g) {
        const SavePlan::Group& group = plan.groups[g];
        const SavePlan::Group& following = plan.groups[g + 1];
        const size_t bucket = collector.bucket_of(following.first_cluster);
        EXPECT_EQ(collector.first_cluster(bucket), following.first_cluster);
        EXPECT_GT(group.record_bytes + collector.bucket_bytes(bucket), limit);
    }

    // A cluster larger than the group memory cannot be saved.
    expect_error<std::invalid_argument>(
        [&] { static_cast<void>(plan_save(collector, 11 * record_bytes)); },
        "memory_budget_bytes cannot hold cluster 2 of 12 points at save: " +
            std::to_string(12 * record_bytes) + " bytes needed, " +
            std::to_string(11 * record_bytes) + " usable"
    );
}

// Building the lists

struct LayoutCase {
    size_t dim;
    size_t padded_dim;
    size_t nbits;
    size_t mem_dim;
    std::optional<RawType> raw_type;
};

TEST(IvfSsdBuildTest, BuildMatchesAnIndependentAssembly) {
    const std::vector<LayoutCase> cases = {
        {100, 128, 9, 128, std::nullopt},        // extra bits only
        {128, 128, 9, 64, std::nullopt},         // suffix sign bits and extra bits
        {960, 1024, 2, 64, std::nullopt},        // 16 records to a page
        {100, 128, 32, 64, RawType::Float32},    // raw records padded to 128 values
        {100, 128, 32, 128, RawType::Uint8},     // 32 raw uint8 records to a page
        {1280, 1280, 32, 64, RawType::Float32},  // two pages per record
    };
    // Uneven clusters: several blocks, short blocks, a full block, one record, none.
    const std::vector<size_t> sizes = {70, 0, 33, 1, 129, 32, 5};
    uint32_t seed = 100;
    for (const LayoutCase& c : cases) {
        for (const MetricType metric : {METRIC_L2, METRIC_IP}) {
            const Layout layout =
                make_layout(c.dim, c.padded_dim, c.nbits, c.mem_dim, c.raw_type);
            const Records records = encode_points(
                layout, metric, sizes.size(), shuffled_assignments(sizes, seed), seed + 1
            );
            seed += 2;
            for (const unsigned id_bits : {32U, 64U}) {
                SCOPED_TRACE(
                    "dim " + std::to_string(c.dim) + " nbits " + std::to_string(c.nbits) +
                    " mem_dim " + std::to_string(c.mem_dim) +
                    (metric == METRIC_L2 ? " L2" : " IP") + " id_bits " +
                    std::to_string(id_bits)
                );
                Collector collector(sizes.size(), records.record_bytes, std::nullopt);
                add_all(collector, records);
                const ClusterTable table = table_of(collector, layout);
                const Built built = build(collector, layout, std::nullopt, id_bits, 3);
                EXPECT_EQ(built.lists.ids.bits(), id_bits);
                expect_lists(built, expected_lists(records, table, id_bits, kFingerprint));
                // Without a budget the records stay.
                EXPECT_EQ(total_records(collector), records.size());
            }
        }
    }
}

TEST(IvfSsdBuildTest, MembersAreOrderedByCentroidDistanceThenId) {
    const Layout layout = make_layout(64, 64, 9, 64, std::nullopt);
    const size_t record_bytes = KeptRecord(layout).bytes();
    // Keys: L2 distances to the center 0 of points along the first axis.
    std::vector<char> bytes(6 * record_bytes);
    PointEncoder encoder(layout, METRIC_L2, quant::RabitqConfig{});
    const std::vector<float> center(64, 0.0F);
    const std::vector<float> radii = {3.0F, -1.0F, 2.0F, 1.0F, -3.0F, 0.5F};
    for (size_t row = 0; row < radii.size(); ++row) {
        std::vector<float> point(64, 0.0F);
        point[row % 4] = radii[row];
        encoder.encode(
            point.data(),
            point.data(),
            center.data(),
            center.data(),
            0,
            row,
            bytes.data() + (row * record_bytes)
        );
    }
    Collector collector(1, record_bytes, std::nullopt);
    collector.append(bytes.data(), radii.size(), 1);
    const Built built = build(collector, layout, std::nullopt, 32, 1);
    // Squared distances 9, 1, 4, 1, 9, 0.25: ties keep increasing ID.
    const std::vector<uint64_t> order = {5, 1, 3, 2, 0, 4};
    for (size_t i = 0; i < order.size(); ++i) {
        EXPECT_EQ(built.lists.ids.get(i), order[i]) << i;
    }
}

TEST(IvfSsdBuildTest, InMemoryAndBudgetedBuildsWriteIdenticalFiles) {
    const Layout layout = make_layout(100, 128, 9, 64, std::nullopt);
    constexpr size_t kNumClusters = 5000;
    std::vector<uint32_t> assignments;
    std::mt19937 rng(77);
    std::uniform_int_distribution<uint32_t> cluster(0, kNumClusters - 1);
    for (size_t row = 0; row < 1500; ++row) {
        // Every fourth point in clusters 0-1, which share bucket 0.
        assignments.push_back(
            row % 4 == 0 ? static_cast<uint32_t>(row % 8 / 4) : cluster(rng)
        );
    }
    const Records records = encode_points(layout, METRIC_IP, kNumClusters, assignments, 78);

    Collector reference(kNumClusters, records.record_bytes, std::nullopt);
    add_all(reference, records, 4);
    const ClusterTable table = table_of(reference, layout);
    const Lists expected = expected_lists(records, table, 32, kFingerprint);
    const Built in_memory = build(reference, layout, std::nullopt, 32, 4);
    expect_lists(in_memory, expected);

    // Both group limits force a split between the two clusters in bucket 0.
    const uint64_t cluster_bytes =
        std::max(table.sizes[0], table.sizes[1]) * records.record_bytes;
    struct Variant {
        size_t stage_records;
        std::vector<size_t> adds;  // rows per add
        std::optional<uint64_t> group_bytes;
        size_t num_threads;
    };
    const std::vector<Variant> variants = {
        {0, {1500}, std::nullopt, 1},
        {3, {7, 13, 1480}, std::nullopt, 4},
        {64, {500, 1, 999}, cluster_bytes + (64 * records.record_bytes), 8},
        {100, {1500}, cluster_bytes + records.record_bytes, 3},
    };
    for (const Variant& variant : variants) {
        SCOPED_TRACE(
            "stage " + std::to_string(variant.stage_records) + " threads " +
            std::to_string(variant.num_threads)
        );
        const ScratchParent parent("ivf-ssd-build-identical");
        Collector collector(kNumClusters, records.record_bytes, parent.path());
        collector.set_stage_bytes(variant.stage_records * records.record_bytes);
        size_t first = 0;
        for (const size_t rows : variant.adds) {
            add_rows(collector, records, first, rows, 37, variant.num_threads);
            first += rows;
        }
        const SavePlan plan = plan_save(collector, variant.group_bytes);
        if (variant.group_bytes.has_value()) {
            ASSERT_GT(plan.groups.size(), 3U);
            EXPECT_EQ(plan.groups[0].end_cluster, 1U);
            EXPECT_EQ(plan.groups[1].end_cluster, 2U);
        }
        const Built built =
            build(collector, layout, variant.group_bytes, 32, variant.num_threads);
        expect_lists(built, expected);
        // Each written group's buckets are gone, the parts of the split too.
        EXPECT_TRUE(directory_entries(scratch_directory(parent)).empty());
    }
}

TEST(IvfSsdBuildTest, WritesAreChunksOfWholeReadUnits) {
    // One record per page: 1100 records take two writes, 1024 pages and 76.
    const Layout layout = make_layout(1024, 1024, 32, 64, RawType::Float32);
    const Records records =
        encode_points(layout, METRIC_L2, 2, shuffled_assignments({1100, 3}, 41), 42);
    Collector collector(2, records.record_bytes, std::nullopt);
    add_all(collector, records);
    const ClusterTable table = table_of(collector, layout);
    const SavePlan plan = plan_save(collector, std::nullopt);
    std::mutex mutex;
    std::vector<std::pair<uint64_t, size_t>> writes;
    CompanionSink sink(layout, table);
    BuiltLists lists = build_lists(
        layout,
        table,
        plan,
        32,
        kFingerprint,
        collector,
        [&](const char* data, size_t size, uint64_t offset) {
            {
                const std::lock_guard<std::mutex> lock(mutex);
                writes.emplace_back(offset, size);
            }
            sink.write(data, size, offset);
        },
        2
    );
    sink.expect_complete();
    std::sort(writes.begin(), writes.end());
    const std::vector<std::pair<uint64_t, size_t>> expected = {
        {page_offset(0), 1024 * kPageBytes},
        {page_offset(1024), 76 * kPageBytes},
        {page_offset(1100), 3 * kPageBytes},
    };
    EXPECT_EQ(writes, expected);
    const Built built{std::move(lists), sink.bytes()};
    expect_lists(built, expected_lists(records, table, 32, kFingerprint));

    // Two-page records: 512 units of 2 pages per write.
    const Layout wide = make_layout(1280, 1280, 32, 64, RawType::Float32);
    const Records wide_records =
        encode_points(wide, METRIC_L2, 1, std::vector<uint32_t>(600, 0), 43);
    Collector wide_collector(1, wide_records.record_bytes, std::nullopt);
    add_all(wide_collector, wide_records);
    const ClusterTable wide_table = table_of(wide_collector, wide);
    writes.clear();
    CompanionSink wide_sink(wide, wide_table);
    static_cast<void>(build_lists(
        wide,
        wide_table,
        plan_save(wide_collector, std::nullopt),
        32,
        kFingerprint,
        wide_collector,
        [&](const char* data, size_t size, uint64_t offset) {
            {
                const std::lock_guard<std::mutex> lock(mutex);
                writes.emplace_back(offset, size);
            }
            wide_sink.write(data, size, offset);
        },
        1
    ));
    wide_sink.expect_complete();
    std::sort(writes.begin(), writes.end());
    const std::vector<std::pair<uint64_t, size_t>> wide_expected = {
        {page_offset(0), 1024 * kPageBytes},
        {page_offset(1024), 176 * kPageBytes},
    };
    EXPECT_EQ(writes, wide_expected);
}

TEST(IvfSsdBuildTest, BudgetedBuildReleasesWrittenGroups) {
    const Layout layout = make_layout(128, 128, 9, 128, std::nullopt);
    const std::vector<size_t> sizes = {30, 30, 30, 30};
    const Records records =
        encode_points(layout, METRIC_L2, sizes.size(), shuffled_assignments(sizes, 61), 62);
    const uint64_t group_bytes = 60 * records.record_bytes;  // two clusters per group
    struct Failure {
        size_t cluster;  // the first write at or after this cluster's pages fails
        bool released;   // whether the first group was written and released
    };
    for (const Failure failure : {Failure{0, false}, Failure{2, true}}) {
        SCOPED_TRACE("failure in cluster " + std::to_string(failure.cluster));
        const ScratchParent parent("ivf-ssd-build-release");
        Collector collector(sizes.size(), records.record_bytes, parent.path());
        add_all(collector, records, 2);
        const ClusterTable table = table_of(collector, layout);
        const SavePlan plan = plan_save(collector, group_bytes);
        ASSERT_EQ(plan.groups.size(), 2U);
        CompanionSink sink(layout, table);
        const uint64_t failing_offset = page_offset(table.first_pages[failure.cluster]);
        EXPECT_THROW(
            static_cast<void>(build_lists(
                layout,
                table,
                plan,
                32,
                kFingerprint,
                collector,
                [&](const char* data, size_t size, uint64_t offset) {
                    if (offset >= failing_offset) {
                        throw std::runtime_error("write failed");
                    }
                    sink.write(data, size, offset);
                },
                1
            )),
            std::runtime_error
        );
        if (failure.released) {
            EXPECT_EQ(
                directory_entries(scratch_directory(parent)),
                (std::vector<std::string>{"bucket-2.rec", "bucket-3.rec"})
            );
            continue;
        }
        // Nothing was released: a second build writes the same lists.
        EXPECT_EQ(directory_entries(scratch_directory(parent)).size(), 4U);
        const Built built = build(collector, layout, group_bytes, 32, 1);
        expect_lists(built, expected_lists(records, table, 32, kFingerprint));
    }
}

TEST(IvfSsdBuildTest, SpaceNeededCountsReleasedGroups) {
    const Layout layout = make_layout(128, 128, 9, 128, std::nullopt);
    // Every group's pages take page_offset(8) - page_offset(0) bytes.
    const uint64_t pages = 8 * kPageBytes;
    const std::vector<uint64_t> sizes(3, 8 * layout.records_per_read);
    const ClusterTable table = make_cluster_table(layout, sizes.data(), sizes.size());
    ASSERT_EQ(companion_bytes(table), kPageBytes + (3 * pages));
    const uint64_t main_bytes = 5 * kPageBytes;
    const auto needed = [&](uint64_t group_records, bool frees_scratch) {
        SavePlan plan;
        for (size_t cluster = 0; cluster < sizes.size(); ++cluster) {
            plan.groups.push_back({cluster, cluster + 1, group_records});
        }
        return space_needed(table, plan, main_bytes, frees_scratch);
    };
    const uint64_t total = companion_bytes(table) + main_bytes;
    EXPECT_EQ(needed(pages, false), total);
    // The first group is written before any records are deleted.
    EXPECT_EQ(needed(2 * pages, true), kPageBytes + pages);
    // Records smaller than their pages leave the largest need to the last group, or to the
    // main file.
    EXPECT_EQ(needed(pages / 8, true), total - (3 * pages / 8));
    EXPECT_EQ(needed(6 * kPageBytes, true), kPageBytes + pages + (4 * kPageBytes));

    // Clusters 1 and 2 share a bucket too large for one group. Its records are copied
    // before cluster 1 is written, and the bucket is deleted after cluster 2.
    SavePlan split;
    split.groups.push_back({0, 1, 2 * pages});
    split.groups.push_back({1, 2, 2 * pages, 4 * pages});
    split.groups.push_back({2, 3, 2 * pages});
    EXPECT_EQ(space_needed(table, split, main_bytes, false), total);
    EXPECT_EQ(
        space_needed(table, split, main_bytes, true),
        kPageBytes + (2 * pages) + (4 * pages) - (2 * pages)
    );
}

TEST(IvfSsdBuildTest, SixtyFourBitStorageKeepsIdsAboveTwoToThe32) {
    const Layout layout = make_layout(64, 64, 9, 64, std::nullopt);
    Records records =
        encode_points(layout, METRIC_L2, 3, shuffled_assignments({4, 5, 6}, 71), 72);
    const uint64_t large_id = uint64_t{1} << 32;
    std::memcpy(records.record(4) + KeptRecord::kIdOffset, &large_id, sizeof(large_id));
    Collector collector(3, records.record_bytes, std::nullopt);
    add_all(collector, records);
    const Built built = build(collector, layout, std::nullopt, 64, 1);
    expect_lists(
        built, expected_lists(records, table_of(collector, layout), 64, kFingerprint)
    );
}

}  // namespace
}  // namespace rabitqlib::ivf_ssd::detail
