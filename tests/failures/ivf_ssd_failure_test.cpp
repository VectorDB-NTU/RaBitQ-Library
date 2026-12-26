#include <fcntl.h>
#include <gtest/gtest.h>
#include <gtest/internal/gtest-port.h>
#include <sys/statvfs.h>
#include <sys/types.h>

#include <atomic>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "direct_io.hpp"
#include "ivf_ssd_test_data.hpp"
#include "rabitqlib/index/ivf_ssd_index.hpp"
#include "rabitqlib/index/types.hpp"
#include "rabitqlib/utils/tools.hpp"
#include "temp_file.hpp"

struct io_context;  // libaio's context

// Isolate fault injection from other tests. The linker wraps pwrite, fstatvfs, io_setup and
// io_destroy for this executable, and the replacement operator new affects the whole
// process. Aligned allocations through std::aligned_alloc bypass it.
namespace {
std::atomic<bool> pwrite_armed{false};
std::atomic<long> pwrites_before_failure{0};

std::atomic<bool> allocation_armed{false};
std::atomic<long> allocations_before_failure{0};

// Count only direct writes to the .ssd file.
bool counted(int fd) {
    const int flags = ::fcntl(fd, F_GETFL);
    return flags >= 0 && (flags & O_DIRECT) != 0;
}

// Disarm after one failure so cleanup can still write.
bool pwrite_fails(int fd) {
    if (pwrite_armed && counted(fd) && pwrites_before_failure.fetch_sub(1) == 0) {
        pwrite_armed = false;
        return true;
    }
    return false;
}

class PwriteFailure {
   public:
    explicit PwriteFailure(long before_failure) {
        pwrites_before_failure = before_failure;
        pwrite_armed = true;
    }
    PwriteFailure(const PwriteFailure&) = delete;
    PwriteFailure& operator=(const PwriteFailure&) = delete;
    ~PwriteFailure() { pwrite_armed = false; }
};

class AllocationFailure {
   public:
    explicit AllocationFailure(long before_failure) {
        allocations_before_failure = before_failure;
        allocation_armed = true;
    }
    AllocationFailure(const AllocationFailure&) = delete;
    AllocationFailure& operator=(const AllocationFailure&) = delete;
    ~AllocationFailure() { allocation_armed = false; }
};

// Free space that fstatvfs reports in place of the real value.
std::optional<uint64_t> simulated_free_bytes;

class FreeSpace {
   public:
    explicit FreeSpace(uint64_t bytes) { simulated_free_bytes = bytes; }
    FreeSpace(const FreeSpace&) = delete;
    FreeSpace& operator=(const FreeSpace&) = delete;
    ~FreeSpace() { simulated_free_bytes.reset(); }
};

// The events of every open AIO context, with a limit that stands in for fs.aio-max-nr.
struct AioEvents {
    std::mutex mutex;
    std::map<io_context*, long> contexts;
    long reserved = 0;
    long limit = 0;  // 0: no limit
};

AioEvents& aio_events() {
    static AioEvents events;
    return events;
}

long reserved_aio_events() {
    const std::lock_guard<std::mutex> lock(aio_events().mutex);
    return aio_events().reserved;
}

class AioLimit {
   public:
    explicit AioLimit(long limit) { set(limit); }
    AioLimit(const AioLimit&) = delete;
    AioLimit& operator=(const AioLimit&) = delete;
    ~AioLimit() { set(0); }

   private:
    static void set(long limit) {
        const std::lock_guard<std::mutex> lock(aio_events().mutex);
        aio_events().limit = limit;
    }
};

void maybe_fail_allocation() {
    if (allocation_armed && allocations_before_failure.fetch_sub(1) == 0) {
        allocation_armed = false;
        throw std::bad_alloc();
    }
}
}  // namespace

extern "C" ssize_t __real_pwrite(int fd, const void* data, size_t size, off_t offset);

extern "C" ssize_t __wrap_pwrite(int fd, const void* data, size_t size, off_t offset) {
    if (pwrite_fails(fd)) {
        errno = EIO;
        return -1;
    }
    return __real_pwrite(fd, data, size, offset);
}

extern "C" int __real_fstatvfs(int fd, struct statvfs* volume);

extern "C" int __wrap_fstatvfs(int fd, struct statvfs* volume) {
    const int result = __real_fstatvfs(fd, volume);
    if (result == 0 && simulated_free_bytes.has_value()) {
        volume->f_bavail = *simulated_free_bytes / volume->f_frsize;
    }
    return result;
}

extern "C" int __real_io_setup(int num_events, io_context** context);
extern "C" int __real_io_destroy(io_context* context);

extern "C" int __wrap_io_setup(int num_events, io_context** context) {
    AioEvents& events = aio_events();
    const std::lock_guard<std::mutex> lock(events.mutex);
    if (events.limit != 0 && events.reserved + num_events > events.limit) {
        return -EAGAIN;
    }
    const int result = __real_io_setup(num_events, context);
    if (result == 0) {
        events.contexts[*context] = num_events;
        events.reserved += num_events;
    }
    return result;
}

extern "C" int __wrap_io_destroy(io_context* context) {
    {
        AioEvents& events = aio_events();
        const std::lock_guard<std::mutex> lock(events.mutex);
        const auto entry = events.contexts.find(context);
        events.reserved -= entry->second;
        events.contexts.erase(entry);
    }
    return __real_io_destroy(context);
}

GTEST_NO_INLINE_ void* operator new(size_t size) {
    maybe_fail_allocation();
    if (void* ptr = std::malloc(size == 0 ? 1 : size)) {
        return ptr;
    }
    throw std::bad_alloc();
}

GTEST_NO_INLINE_ void* operator new(size_t size, const std::nothrow_t&) noexcept {
    try {
        return ::operator new(size);
    } catch (...) { return nullptr; }
}

// The analyzer models delete as freeing before entering these replacements.
GTEST_NO_INLINE_ void operator delete(void* ptr) noexcept {
    std::free(ptr);  // NOLINT(clang-analyzer-cplusplus.NewDelete)
}
GTEST_NO_INLINE_ void operator delete(void* ptr, size_t) noexcept {
    std::free(ptr);  // NOLINT(clang-analyzer-cplusplus.NewDelete)
}

namespace {

// Bound each sweep in case the injected failure persists.
constexpr long kMaxAllocations = 4096;
constexpr long kMaxWrites = 256;

using rabitq_test::same_files;
using rabitq_test::ScratchParent;
using rabitqlib::AddOptions;
using rabitqlib::IvfSsdIndex;
using rabitqlib::IvfSsdOptions;
using rabitqlib::IvfSsdSearchOptions;

constexpr size_t kDim = 100;
constexpr size_t kNumClusters = 8;
constexpr size_t kNumPoints = 400;
constexpr size_t kFirstBatch = 100;

std::vector<float> clustered(size_t num_points, uint32_t seed) {
    return rabitq_test::clustered(num_points, kDim, kNumClusters, seed);
}

std::vector<float> cluster_means(const std::vector<float>& data) {
    return rabitq_test::cluster_means(data, kDim, kNumClusters);
}

IvfSsdOptions index_options() {
    IvfSsdOptions options;
    options.routing = rabitqlib::ivf_ssd::Routing::Flat;
    options.nbits = 9;
    options.mem_dim = 64;
    options.seed = 5;
    return options;
}

IvfSsdOptions budgeted(IvfSsdOptions options, size_t budget, const ScratchParent& scratch) {
    options.memory_budget_bytes = budget;
    options.scratch_dir = scratch.path().c_str();
    return options;
}

AddOptions one_thread() {
    AddOptions options;
    options.num_threads = 1;
    return options;
}

std::unique_ptr<IvfSsdIndex> filled_index(
    const IvfSsdOptions& options,
    const std::vector<float>& data,
    const std::vector<float>& means
) {
    auto index = std::make_unique<IvfSsdIndex>(kDim, kNumClusters, options);
    index->set_centroids(means.data());
    index->add(data.data(), kFirstBatch, one_thread());
    index->add(data.data() + (kFirstBatch * kDim), kNumPoints - kFirstBatch, one_thread());
    return index;
}

// A tight budget forces save to write several groups of clusters.
size_t smallest_budget(
    const std::vector<float>& data,
    const std::vector<float>& means,
    const ScratchParent& scratch
) {
    const rabitq_test::TempFile temp("ivf_ssd_failure_budget_probe");
    const auto fits = [&](size_t budget) {
        try {
            filled_index(budgeted(index_options(), budget, scratch), data, means)
                ->save(temp.path().c_str());
            return true;
        } catch (const std::invalid_argument&) { return false; }
    };
    return rabitq_test::smallest_fitting_budget(fits);
}

// Fail successive calls to operator new during the first add. Even a failure after
// training and routing must leave the index untrained, empty and ready to retry.
TEST(IvfSsdFailureTest, FailedAllocationLeavesTheFirstAddUntrained) {
    constexpr size_t kPoints = 4 * kNumClusters;
    const std::vector<float> data = clustered(kPoints, 16);
    IvfSsdOptions irq = index_options();
    irq.routing = rabitqlib::ivf_ssd::Routing::IRQ;
    irq.nbits = 32;
    for (const IvfSsdOptions& options : {index_options(), irq}) {
        const bool flat = options.routing == rabitqlib::ivf_ssd::Routing::Flat;
        SCOPED_TRACE(flat ? "flat routing, 9 bits" : "IRQ routing, raw vectors");
        long failures = 0;
        bool succeeded = false;
        for (long before_failure = 0; before_failure < kMaxAllocations; ++before_failure) {
            IvfSsdIndex index(kDim, kNumClusters, options);
            bool failed = false;
            {
                const AllocationFailure failure(before_failure);
                try {
                    index.add(data.data(), kPoints, one_thread());
                } catch (const std::bad_alloc&) { failed = true; }
            }
            if (!failed) {
                succeeded = true;
                break;
            }
            ++failures;
            ASSERT_FALSE(index.is_trained()) << before_failure;
            ASSERT_EQ(index.num_stored_points(), 0U) << before_failure;
            ASSERT_EQ(index.num_clusters(), kNumClusters) << before_failure;
            ASSERT_EQ(index.num_inner_clusters(), 0U) << before_failure;
            ASSERT_EQ(index.seed(), std::optional<uint32_t>(5)) << before_failure;
            ASSERT_EQ(index.add(data.data(), kPoints, one_thread()), 0) << before_failure;
            ASSERT_EQ(index.num_stored_points(), kPoints) << before_failure;
        }
        EXPECT_TRUE(succeeded);
        EXPECT_GT(failures, 0);
        RecordProperty(
            flat ? "flat_allocation_failures" : "irq_allocation_failures",
            std::to_string(failures)
        );
    }
}

// A failed in-memory add must leave the index unchanged. After retrying the second
// batch, both files must match a clean build.
TEST(IvfSsdFailureTest, FailedAllocationLeavesAnInMemoryAddUnchanged) {
    RABITQ_SKIP_WITHOUT_DIRECT_IO();
    const std::vector<float> data = clustered(kNumPoints, 12);
    const std::vector<float> means = cluster_means(data);
    const rabitq_test::TempFile expected("ivf_ssd_failure_memory_reference");
    filled_index(index_options(), data, means)->save(expected.path().c_str(), 1);
    IvfSsdIndex index(kDim, kNumClusters, index_options());
    index.set_centroids(means.data());
    index.add(data.data(), kFirstBatch, one_thread());
    long failures = 0;
    bool succeeded = false;
    for (long before_failure = 0; before_failure < kMaxAllocations; ++before_failure) {
        bool failed = false;
        {
            const AllocationFailure failure(before_failure);
            try {
                index.add(
                    data.data() + (kFirstBatch * kDim),
                    kNumPoints - kFirstBatch,
                    one_thread()
                );
            } catch (const std::bad_alloc&) { failed = true; }
        }
        if (!failed) {
            succeeded = true;
            break;
        }
        ++failures;
        ASSERT_EQ(index.num_stored_points(), kFirstBatch);
    }
    ASSERT_TRUE(succeeded);
    EXPECT_GT(failures, 0);
    RecordProperty("allocation_failures", std::to_string(failures));
    const rabitq_test::TempFile temp("ivf_ssd_failure_memory_saved");
    index.save(temp.path().c_str(), 1);
    EXPECT_TRUE(same_files(temp.path(), expected.path()));
}

// Under a memory budget, each failed .ssd write must leave the index trained
// with no points. Add the points again and compare the saved files with a clean build.
TEST(IvfSsdFailureTest, FailureAfterWritingBeganLeavesTrainedEmptyIndex) {
    RABITQ_SKIP_WITHOUT_DIRECT_IO();
    const std::vector<float> data = clustered(kNumPoints, 14);
    const std::vector<float> means = cluster_means(data);
    const rabitq_test::TempFile expected("ivf_ssd_failure_consumed_reference");
    filled_index(index_options(), data, means)->save(expected.path().c_str(), 1);
    const ScratchParent parent("ivf-ssd-failure-index-consumed");
    const IvfSsdOptions options =
        budgeted(index_options(), smallest_budget(data, means, parent), parent);
    long failures = 0;
    bool succeeded = false;
    for (long before_failure = 0; before_failure < kMaxWrites; ++before_failure) {
        const auto index = filled_index(options, data, means);
        const rabitq_test::TempFile temp("ivf_ssd_failure_consumed");
        bool failed = false;
        try {
            const PwriteFailure failure(before_failure);
            index->save(temp.path().c_str());
        } catch (const std::runtime_error& error) {
            failed = true;
            const std::string message = error.what();
            EXPECT_EQ(message.rfind("IVF-SSD cannot write ", 0), 0U) << message;
            EXPECT_NE(message.find(": Input/output error"), std::string::npos) << message;
        }
        if (!failed) {
            EXPECT_TRUE(same_files(temp.path(), expected.path()));
            succeeded = true;
            break;
        }
        ++failures;
        EXPECT_FALSE(std::filesystem::exists(temp.path()));
        EXPECT_FALSE(std::filesystem::exists(temp.path() + ".ssd"));
        EXPECT_TRUE(index->is_trained());
        EXPECT_EQ(index->num_stored_points(), 0U);
        EXPECT_EQ(index->num_points(), 0U);
        EXPECT_EQ(parent.num_entries(), 0U);
        EXPECT_EQ(index->add(data.data(), kNumPoints, one_thread()), 0);
        index->save(temp.path().c_str());
        EXPECT_TRUE(same_files(temp.path(), expected.path()));
    }
    EXPECT_TRUE(succeeded);
    EXPECT_GT(failures, 0);
    RecordProperty("failed_writes", std::to_string(failures));
}

// save must find a lack of space before it consumes the scratch files. Those files are on
// the same file system here, so deleting them makes room for the main file.
TEST(IvfSsdFailureTest, LackOfSpaceKeepsThePoints) {
    RABITQ_SKIP_WITHOUT_DIRECT_IO();
    const std::vector<float> data = clustered(kNumPoints, 22);
    const std::vector<float> means = cluster_means(data);
    const rabitq_test::TempFile expected("ivf_ssd_failure_space_reference");
    filled_index(index_options(), data, means)->save(expected.path().c_str());
    const uint64_t companion_bytes = std::filesystem::file_size(expected.path() + ".ssd");
    const ScratchParent parent("ivf-ssd-failure-space");
    const IvfSsdOptions budgeted_options =
        budgeted(index_options(), size_t{1} << 40, parent);
    struct Case {
        const IvfSsdOptions& options;
        uint64_t too_little;
        uint64_t enough;
    };
    const IvfSsdOptions in_memory_options = index_options();
    for (const Case& c :
         {Case{in_memory_options, companion_bytes, 2 * companion_bytes},
          Case{budgeted_options, companion_bytes - 4096, companion_bytes}}) {
        SCOPED_TRACE(c.options.scratch_dir == nullptr ? "in memory" : "with a budget");
        const auto index = filled_index(c.options, data, means);
        const rabitq_test::TempFile temp("ivf_ssd_failure_space");
        try {
            const FreeSpace space(c.too_little);
            index->save(temp.path().c_str());
            ADD_FAILURE() << "a save without room for the index succeeded";
        } catch (const std::runtime_error& error) {
            EXPECT_NE(
                std::string(error.what()).find(" bytes of free space needed, "),
                std::string::npos
            ) << error.what();
        }
        EXPECT_EQ(index->num_stored_points(), kNumPoints);
        EXPECT_FALSE(std::filesystem::exists(temp.path()));
        EXPECT_FALSE(std::filesystem::exists(temp.path() + ".ssd"));
        const FreeSpace space(c.enough);
        index->save(temp.path().c_str());
        EXPECT_TRUE(same_files(temp.path(), expected.path()));
    }
}

// A symbolic link is written in place, so the index behind it must stay as it is until the
// main file is written.
TEST(IvfSsdFailureTest, RefusedSaveKeepsTheIndexBehindALink) {
    RABITQ_SKIP_WITHOUT_DIRECT_IO();
    const std::vector<float> data = clustered(kNumPoints, 23);
    const std::vector<float> means = cluster_means(data);
    const rabitq_test::TempFile target("ivf_ssd_failure_link_target");
    const rabitq_test::TempFile link("ivf_ssd_failure_link");
    std::filesystem::create_symlink(target.path(), link.path());
    filled_index(index_options(), data, means)->save(link.path().c_str());

    // Another seed gives a main file with other contents.
    IvfSsdOptions options = index_options();
    options.seed = *options.seed + 1;
    const auto index = filled_index(options, data, means);
    {
        const FreeSpace space(0);
        EXPECT_THROW(index->save(link.path().c_str()), std::runtime_error);
    }
    EXPECT_EQ(IvfSsdIndex::load(link.path().c_str()).num_points(), kNumPoints);

    const rabitq_test::TempFile expected("ivf_ssd_failure_link_reference");
    filled_index(options, data, means)->save(expected.path().c_str());
    index->save(link.path().c_str());
    EXPECT_TRUE(std::filesystem::is_symlink(link.path()));
    EXPECT_TRUE(same_files(link.path(), expected.path()));
}

std::vector<rabitqlib::Id> nearest(
    const IvfSsdIndex& index,
    const std::vector<float>& queries,
    size_t num_threads,
    size_t queue_depth
) {
    constexpr size_t kTopK = 5;
    const size_t num_queries = queries.size() / kDim;
    IvfSsdSearchOptions options;
    options.nprobe = kNumClusters;
    options.drain_alpha = 1.0F;
    options.num_threads = num_threads;
    options.queue_depth = queue_depth;
    std::vector<rabitqlib::Id> ids(num_queries * kTopK);
    index.search(queries.data(), num_queries, kTopK, ids.data(), nullptr, options);
    return ids;
}

TEST(IvfSsdFailureTest, ContextsReserveTheLargestQueueDepth) {
    RABITQ_SKIP_WITHOUT_DIRECT_IO();
    const std::vector<float> data = clustered(kNumPoints, 18);
    const std::vector<float> queries = clustered(4, 19);
    {
        const rabitq_test::TempFile temp("ivf_ssd_failure_queue_depth");
        const auto index = filled_index(index_options(), data, cluster_means(data));
        index->save(temp.path().c_str());
        const std::vector<rabitqlib::Id> expected = nearest(*index, queries, 1, 16);
        EXPECT_EQ(reserved_aio_events(), 16);
        EXPECT_EQ(nearest(*index, queries, 1, 3), expected);
        EXPECT_EQ(reserved_aio_events(), 16);
        EXPECT_EQ(nearest(*index, queries, 1, 40), expected);
        EXPECT_EQ(reserved_aio_events(), 40);
    }
    EXPECT_EQ(reserved_aio_events(), 0);
}

// The first search takes the only context that the limit allows. A search that needs
// another one fails, and must not keep the next search from using the first.
TEST(IvfSsdFailureTest, SearchRecoversAfterReachingTheAioLimit) {
    RABITQ_SKIP_WITHOUT_DIRECT_IO();
    if (rabitqlib::default_threads() < 2) {
        GTEST_SKIP() << "needs two threads";
    }
    constexpr size_t kMaxQueueDepth = 200;
    const std::vector<float> data = clustered(kNumPoints, 20);
    const std::vector<float> queries = clustered(16, 21);
    const rabitq_test::TempFile temp("ivf_ssd_failure_aio_limit");
    const auto index = filled_index(index_options(), data, cluster_means(data));
    index->save(temp.path().c_str());
    const AioLimit limit(kMaxQueueDepth);
    const std::vector<rabitqlib::Id> expected = nearest(*index, queries, 1, kMaxQueueDepth);
    for (int attempt = 0; attempt < 2; ++attempt) {
        try {
            static_cast<void>(nearest(*index, queries, 2, kMaxQueueDepth));
            ADD_FAILURE() << "a search used more contexts than the limit allows";
        } catch (const std::runtime_error& error) {
            EXPECT_NE(
                std::string(error.what()).find("raise fs.aio-max-nr"), std::string::npos
            ) << error.what();
        }
        EXPECT_EQ(nearest(*index, queries, 1, kMaxQueueDepth), expected);
    }
}

}  // namespace
