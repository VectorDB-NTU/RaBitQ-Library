#include <gtest/gtest.h>
#include <gtest/internal/gtest-port.h>
#include <omp.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <ios>
#include <iterator>
#include <new>
#include <optional>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "rabitqlib/clustering/rabitqkmeans.hpp"
#include "rabitqlib/index/hnsw/hnsw.hpp"
#include "rabitqlib/index/hnsw_index.hpp"
#include "rabitqlib/index/types.hpp"
#include "temp_file.hpp"

namespace {
std::atomic<bool> fail_enabled{false};
std::atomic<size_t> allocations_before_failure{0};
size_t allocation_size = 0;
const rabitqlib::hnsw::HierarchicalNSW* watched_index = nullptr;
size_t watched_count = 0;

class AllocationFailure {
   public:
    explicit AllocationFailure(size_t before_failure, size_t size = 0) {
        allocations_before_failure = before_failure;
        allocation_size = size;
        fail_enabled = true;
    }
    ~AllocationFailure() { fail_enabled = false; }
};
}  // namespace

// This executable is separate from the normal suite so fault injection cannot
// affect unrelated tests. Each failure is one-shot, allowing cleanup to allocate.
GTEST_NO_INLINE_ void* operator new(size_t size) {
    if (fail_enabled && (allocation_size == 0 || allocation_size == size) &&
        (watched_index == nullptr || watched_index->num_points() == watched_count)) {
        if (allocations_before_failure.fetch_sub(1) == 0) {
            fail_enabled = false;
            throw std::bad_alloc();
        }
    }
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

namespace rabitqlib::hnsw {
namespace {
constexpr size_t kDim = 64;
constexpr size_t kAdded = 3;
constexpr size_t kCapacity = 8;

struct Fixture {
    std::array<float, kCapacity * kDim> data{};
    std::array<float, kDim> centroid{};
    std::array<PID, kCapacity> clusters{};

    Fixture() {
        // Runtime/tool startup allocations are not index allocations and must
        // happen before the global new hook starts injecting failures.
        (void)omp_get_max_threads();
        std::mt19937 generator(42);
        std::uniform_real_distribution<float> distribution(-1, 1);
        for (auto& value : data) {
            value = distribution(generator);
        }
    }

    void build(HierarchicalNSW& index) const {
        auto ids = clusters;
        index.construct(1, centroid.data(), 1, data.data(), ids.data(), 1, false);
    }
};

std::vector<char> saved_bytes(const HierarchicalNSW& index, const std::string& path) {
    index.save(path.c_str());
    std::ifstream file(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
}

TEST(HnswConstructionAllocationTest, EveryAllocationFailureLeavesEmptyReusableIndex) {
    Fixture fixture;
    const rabitq_test::TempFile path_file("rabitq_hnsw_construct_retry.index");
    // A retry keeps no state from the failed attempt: with one thread it builds the
    // same graph as a new index.
    std::vector<char> fresh;
    {
        HierarchicalNSW index(kCapacity, kDim, 4, 2, 10, 1);
        auto clusters = fixture.clusters;
        index.construct(
            1, fixture.centroid.data(), kAdded, fixture.data.data(), clusters.data(), 1
        );
        fresh = saved_bytes(index, path_file.path());
    }
    for (const size_t threads : {1U, 4U}) {
        SCOPED_TRACE(threads);
        size_t failures = 0;
        bool succeeded = false;
        for (size_t allocation = 0; allocation < 512; ++allocation) {
            SCOPED_TRACE(allocation);
            HierarchicalNSW index(kCapacity, kDim, 4, 2, 10, 1);
            auto clusters = fixture.clusters;
            bool failed = false;
            {
                AllocationFailure failure(allocation);
                try {
                    index.construct(
                        1,
                        fixture.centroid.data(),
                        kAdded,
                        fixture.data.data(),
                        clusters.data(),
                        threads,
                        false
                    );
                } catch (const std::bad_alloc&) { failed = true; }
            }
            if (!failed) {
                succeeded = true;
                break;
            }
            ++failures;
            EXPECT_EQ(index.num_points(), 0U);
            EXPECT_EQ(index.num_stored_points(), 0U);
            EXPECT_EQ(index.max_elements(), kCapacity);
            EXPECT_EQ(index.num_clusters(), 0U);
            const auto empty = index.search(fixture.data.data(), 1, 1, kCapacity, 1);
            ASSERT_EQ(empty.size(), 1U);
            EXPECT_TRUE(empty[0].empty());
            ASSERT_NO_THROW(index.construct(
                1,
                fixture.centroid.data(),
                kAdded,
                fixture.data.data(),
                clusters.data(),
                threads,
                false
            ));
            EXPECT_EQ(index.num_points(), kAdded);
            EXPECT_EQ(index.num_clusters(), 1U);
            const auto results = index.search(fixture.data.data(), kAdded, 1, kCapacity, 1);
            for (size_t i = 0; i < kAdded; ++i) {
                ASSERT_EQ(results[i].size(), 1U);
                EXPECT_EQ(results[i][0].second, i);
            }
            if (threads == 1) {
                EXPECT_TRUE(saved_bytes(index, path_file.path()) == fresh);
            }
        }
        EXPECT_GT(failures, 0U);
        EXPECT_TRUE(succeeded);
    }
}

TEST(HnswFirstAddAllocationTest, EveryAllocationFailureKeepsCentroidsAndAnEmptyGraph) {
    Fixture fixture;
    for (const size_t threads : {1U, 4U}) {
        SCOPED_TRACE(threads);
        size_t failures = 0;
        bool succeeded = false;
        for (size_t allocation = 0; allocation < 512; ++allocation) {
            SCOPED_TRACE(allocation);
            HierarchicalNSW index(kCapacity, kDim, 4, 2, 10, 1);
            index.set_centroids(1, fixture.centroid.data());
            bool failed = false;
            {
                AllocationFailure failure(allocation);
                try {
                    index.add(fixture.data.data(), kAdded, nullptr, false, threads);
                } catch (const std::bad_alloc&) { failed = true; }
            }
            if (!failed) {
                succeeded = true;
                break;
            }
            ++failures;
            EXPECT_EQ(index.num_stored_points(), 0U);
            EXPECT_TRUE(index.is_trained());
            EXPECT_EQ(index.num_clusters(), 1U);
            const auto empty = index.search(fixture.data.data(), 1, 1, kCapacity, 1);
            ASSERT_EQ(empty.size(), 1U);
            EXPECT_TRUE(empty[0].empty());
            ASSERT_NO_THROW(
                index.add(fixture.data.data(), kAdded, nullptr, false, threads)
            );
            const auto results = index.search(fixture.data.data(), kAdded, 1, kCapacity, 1);
            for (size_t i = 0; i < kAdded; ++i) {
                ASSERT_EQ(results[i].size(), 1U);
                EXPECT_EQ(results[i][0].second, i);
            }
        }
        EXPECT_GT(failures, 0U);
        EXPECT_TRUE(succeeded);
    }
}

TEST(HnswResizeAllocationTest, FailurePreservesEveryLinkOwner) {
    Fixture fixture;
    size_t failures = 0;
    bool succeeded = false;
    for (size_t allocation = 0; allocation < 32; ++allocation) {
        SCOPED_TRACE(allocation);
        HierarchicalNSW index(kCapacity, kDim, 4, 2, 10, 1);
        auto clusters = fixture.clusters;
        index.construct(
            1,
            fixture.centroid.data(),
            kCapacity,
            fixture.data.data(),
            clusters.data(),
            1,
            false
        );
        const auto before = index.search(fixture.data.data(), kCapacity, 3, kCapacity, 1);
        bool failed = false;
        {
            AllocationFailure failure(allocation);
            try {
                index.resize(2 * kCapacity);
            } catch (const std::bad_alloc&) { failed = true; }
        }
        EXPECT_EQ(index.num_points(), kCapacity);
        EXPECT_EQ(index.search(fixture.data.data(), kCapacity, 3, kCapacity, 1), before);
        if (!failed) {
            EXPECT_EQ(index.max_elements(), 2 * kCapacity);
            succeeded = true;
            break;
        }
        ++failures;
        EXPECT_EQ(index.max_elements(), kCapacity);
        ASSERT_NO_THROW(index.resize(2 * kCapacity));
        EXPECT_EQ(index.search(fixture.data.data(), kCapacity, 3, kCapacity, 1), before);
    }
    EXPECT_GT(failures, 0U);
    EXPECT_TRUE(succeeded);
}

TEST(HnswAddAllocationTest, AllocatesReturnedIdsBeforeMutation) {
    Fixture fixture;
    HierarchicalNSW index(kCapacity, kDim, 4, 2, 10, 1);
    fixture.build(index);
    bool preparation_failed = false;
    {
        AllocationFailure failure(0, kAdded * sizeof(PID));
        try {
            index.add(fixture.data.data() + kDim, kAdded, fixture.clusters.data());
        } catch (const std::bad_alloc&) { preparation_failed = true; }
    }
    ASSERT_TRUE(preparation_failed);
    EXPECT_EQ(index.num_points(), 1U);
    watched_index = &index;
    watched_count = 1 + kAdded;
    std::vector<PID> ids;
    bool failed = false;
    {
        AllocationFailure failure(0, kAdded * sizeof(PID));
        try {
            ids = index.add(fixture.data.data() + kDim, kAdded, fixture.clusters.data());
        } catch (const std::bad_alloc&) { failed = true; }
    }
    watched_index = nullptr;
    EXPECT_FALSE(failed);
    EXPECT_EQ(ids, (std::vector<PID>{1, 2, 3}));
    EXPECT_EQ(index.num_points(), 1 + kAdded);
}

TEST(HnswAddAllocationTest, PreparationFailurePreservesIndex) {
    for (const size_t threads : {1U, 4U}) {
        SCOPED_TRACE(threads);
        Fixture fixture;
        HierarchicalNSW index(kCapacity, kDim, 4, 2, 10, 1);
        fixture.build(index);
        const auto before = index.search(fixture.data.data(), 1, 1, kCapacity, 1);
        bool failed = false;
        {
            AllocationFailure failure(0, kDim * sizeof(float));
            try {
                index.add(
                    fixture.data.data() + kDim,
                    kAdded,
                    fixture.clusters.data(),
                    false,
                    threads
                );
            } catch (const std::bad_alloc&) { failed = true; }
        }
        ASSERT_TRUE(failed);
        EXPECT_EQ(index.num_points(), 1U);
        EXPECT_EQ(index.search(fixture.data.data(), 1, 1, kCapacity, 1), before);
        EXPECT_EQ(
            index.add(fixture.data.data() + kDim, kAdded, fixture.clusters.data()),
            (std::vector<PID>{1, 2, 3})
        );
    }
}

TEST(HnswAddAllocationTest, EveryAllocationFailureLeavesUsableIndex) {
    Fixture fixture;
    const std::string path =
        ::testing::TempDir() + "rabitq_hnsw_add_allocation_failure.index";
    // Exercise interrupted promotions from level 0 (freeing the upper list) and
    // level 1 (retaining its lower part). Use this platform's default engine,
    // just as HNSW does, so the selected seeds work across standard libraries.
    std::array<size_t, 2> seeds{};
    for (size_t level = 0; level < seeds.size(); ++level) {
        for (size_t seed = 1; seed < 10000; ++seed) {
            std::default_random_engine generator(seed);
            std::uniform_real_distribution<double> distribution(0, 1);
            const auto built_level =
                static_cast<size_t>(-std::log(distribution(generator)) / std::log(2.0));
            const auto added_level =
                static_cast<size_t>(-std::log(distribution(generator)) / std::log(2.0));
            if (built_level == level && added_level > level) {
                seeds[level] = seed;
                break;
            }
        }
        ASSERT_NE(seeds[level], 0U);
    }
    for (const size_t seed : seeds) {
        SCOPED_TRACE(seed);
        for (const size_t threads : {1U, 4U}) {
            SCOPED_TRACE(threads);
            size_t failures = 0;
            size_t linking_failures = 0;
            bool succeeded = false;
            for (size_t allocation = 0; allocation < 256; ++allocation) {
                SCOPED_TRACE(allocation);
                HierarchicalNSW index(kCapacity, kDim, 4, 2, 10, seed);
                fixture.build(index);
                bool failed = false;
                {
                    AllocationFailure failure(allocation);
                    try {
                        index.add(
                            fixture.data.data() + kDim,
                            kAdded,
                            fixture.clusters.data(),
                            false,
                            threads
                        );
                    } catch (const std::bad_alloc&) { failed = true; }
                }
                failures += failed ? 1 : 0;
                linking_failures += (failed && index.num_points() > 1) ? 1 : 0;
                const auto results = index.search(fixture.data.data(), 1, 1, kCapacity, 1);
                ASSERT_EQ(results.size(), 1U);
                ASSERT_EQ(results[0].size(), 1U);
                EXPECT_EQ(results[0][0].second, 0U);
                ASSERT_NO_THROW(index.save(path.c_str()));
                HierarchicalNSW loaded;
                ASSERT_NO_THROW(loaded.load(path.c_str()));
                EXPECT_EQ(loaded.num_points(), index.num_points());
                EXPECT_EQ(loaded.search(fixture.data.data(), 1, 1, kCapacity, 1), results);
                const auto next_id = static_cast<PID>(loaded.num_stored_points());
                EXPECT_EQ(
                    loaded.add(
                        fixture.data.data() + ((1 + kAdded) * kDim),
                        1,
                        fixture.clusters.data()
                    ),
                    (std::vector<PID>{next_id})
                );
                if (!failed) {
                    succeeded = true;
                    break;
                }
            }
            EXPECT_GT(failures, 0U);
            EXPECT_GT(linking_failures, 0U);
            EXPECT_TRUE(succeeded);
        }
    }
    std::filesystem::remove(path);
}

TEST(HnswRemoveAllocationTest, FailureRemovesNothing) {
    Fixture fixture;
    HierarchicalNSW index(kCapacity, kDim, 4, 2, 10, 1);
    auto ids = fixture.clusters;
    index.construct(
        1, fixture.centroid.data(), kCapacity, fixture.data.data(), ids.data(), 1, false
    );
    const auto before =
        index.search(fixture.data.data(), kCapacity, kCapacity, kCapacity, 1);
    const std::array<PID, 3> labels{0, 4, 7};
    bool failed = false;
    {
        // The only allocation in remove holds the resolved internal ids.
        AllocationFailure failure(0, labels.size() * sizeof(PID));
        try {
            index.remove(labels.data(), labels.size());
        } catch (const std::bad_alloc&) { failed = true; }
    }
    ASSERT_TRUE(failed);
    EXPECT_EQ(
        index.search(fixture.data.data(), kCapacity, kCapacity, kCapacity, 1), before
    );
    EXPECT_EQ(index.remove(labels.data(), labels.size()), labels.size());
}

// HnswIndex trains a staged index and fills it on the first add, so a failed operator new
// anywhere, also after training has succeeded, leaves the index untrained, empty and with
// its capacity, and a retry succeeds. Aligned storage and Eigen allocate with
// malloc-style calls and are not injected here.
TEST(HnswIndexFirstAddAllocationTest, EveryOperatorNewFailureLeavesTheIndexUntrained) {
    (void)omp_get_max_threads();
    constexpr size_t kPoints = 40;
    std::mt19937 generator(3);
    std::normal_distribution<float> normal;
    std::vector<float> data(kPoints * kDim);
    for (auto& value : data) {
        value = normal(generator);
    }
    AddOptions options;
    options.num_threads = 1;
    // With a reserved capacity, and with the initial capacity of one point that the
    // first add must grow.
    for (const size_t reserved : {size_t{64}, size_t{0}}) {
        SCOPED_TRACE(reserved);
        const size_t capacity = std::max<size_t>(reserved, 1);
        const auto new_index = [reserved] {
            HnswOptions settings;
            settings.num_clusters = 2;
            settings.M = 4;
            settings.ef_construction = 10;
            settings.seed = 11;
            HnswIndex index(kDim, settings);
            index.cp().niter = 2;
            index.reserve(reserved);
            return index;
        };

        size_t failures = 0;
        bool succeeded = false;
        for (size_t allocation = 0; allocation < 8192; ++allocation) {
            SCOPED_TRACE(allocation);
            HnswIndex index = new_index();
            bool failed = false;
            {
                AllocationFailure failure(allocation);
                try {
                    index.add(data.data(), kPoints, options);
                } catch (const std::bad_alloc&) { failed = true; }
            }
            if (!failed) {
                succeeded = true;
                break;
            }
            ++failures;
            ASSERT_FALSE(index.is_trained());
            ASSERT_EQ(index.num_stored_points(), 0U);
            ASSERT_EQ(index.capacity(), capacity);
            ASSERT_EQ(index.seed(), std::optional<uint64_t>(11));
            ASSERT_EQ(index.add(data.data(), kPoints, options), 0);
            ASSERT_EQ(index.num_points(), kPoints);
        }
        EXPECT_GT(failures, 0U);
        EXPECT_TRUE(succeeded);
    }
}

// A failed operator new during shrink_to_fit leaves the capacity and the search results
// unchanged. Points added afterwards must still fit the storage of the old capacity (ASan
// reports an overflow if the storage has already shrunk), and a retry succeeds.
TEST(HnswIndexShrinkAllocationTest, EveryOperatorNewFailureKeepsTheIndex) {
    (void)omp_get_max_threads();
    constexpr size_t kPoints = 40, kReserved = 100, kTop = 5;
    std::mt19937 generator(4);
    std::normal_distribution<float> normal;
    std::vector<float> data(2 * kPoints * kDim);
    for (auto& value : data) {
        value = normal(generator);
    }
    HnswOptions settings;
    settings.num_clusters = 2;
    settings.M = 4;
    settings.ef_construction = 10;
    settings.seed = 12;
    AddOptions options;
    options.num_threads = 1;
    const auto search = [&](const HnswIndex& index) {
        std::vector<Id> ids(kPoints * kTop);
        std::vector<float> distances(kPoints * kTop);
        index.search(data.data(), kPoints, kTop, ids.data(), distances.data());
        return std::make_pair(ids, distances);
    };

    size_t failures = 0;
    bool succeeded = false;
    for (size_t allocation = 0; allocation < 32; ++allocation) {
        SCOPED_TRACE(allocation);
        HnswIndex index(kDim, settings);
        index.cp().niter = 2;
        index.reserve(kReserved);
        index.add(data.data(), kPoints, options);
        const auto before = search(index);
        bool failed = false;
        {
            AllocationFailure failure(allocation);
            try {
                index.shrink_to_fit();
            } catch (const std::bad_alloc&) { failed = true; }
        }
        EXPECT_EQ(search(index), before);
        if (!failed) {
            EXPECT_EQ(index.capacity(), kPoints);
            succeeded = true;
            break;
        }
        ++failures;
        ASSERT_EQ(index.capacity(), kReserved);
        ASSERT_EQ(index.num_points(), kPoints);
        index.add(data.data() + (kPoints * kDim), kPoints, options);
        ASSERT_EQ(index.capacity(), kReserved);
        const auto after_add = search(index);
        ASSERT_NO_THROW(index.shrink_to_fit());
        EXPECT_EQ(index.capacity(), 2 * kPoints);
        EXPECT_EQ(search(index), after_add);
    }
    EXPECT_GT(failures, 0U);
    EXPECT_TRUE(succeeded);
}
}  // namespace
}  // namespace rabitqlib::hnsw
