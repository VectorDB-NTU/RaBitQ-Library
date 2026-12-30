#include "common/visited_set.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <random>
#include <type_traits>
#include <unordered_set>
#include <utility>
#include <vector>

#include "common/visited_pool.hpp"
#include "common/visited_set_epoch.hpp"
#include "common/visited_set_hash.hpp"
#include "rabitqlib/index/types.hpp"

namespace rabitqlib {
struct HashBasedVisitedSetTestAccess {
    static void set_epoch(HashBasedVisitedSet& visited, uint32_t epoch) {
        visited.epoch_ = epoch;
    }

    static size_t capacity(const HashBasedVisitedSet& visited) {
        return visited.table_.size();
    }
};
}  // namespace rabitqlib

namespace {

using rabitqlib::EpochBasedVisitedSet;
using rabitqlib::HashBasedVisitedSet;
using rabitqlib::PID;
using rabitqlib::VisitedSet;

static_assert(
    std::is_same_v<VisitedSet, HashBasedVisitedSet>,
    "HashBasedVisitedSet must remain the default visited-set implementation"
);

TEST(VisitedSetPoolTest, TransfersOwnershipAndClearsReusedStorage) {
    rabitqlib::VisitedSetPool pool(1, 64);
    auto visited = pool.acquire();
    auto* storage = visited.get();
    visited->set(7);
    pool.release(std::move(visited));
    EXPECT_EQ(visited, nullptr);
    auto reused = pool.acquire();
    EXPECT_EQ(reused.get(), storage);
    EXPECT_FALSE(reused->get(7));
    auto another = pool.acquire();
    EXPECT_NE(another.get(), reused.get());
}

template <typename Set>
void expect_basic_visited_set_behavior() {
    constexpr size_t kNumElements = 1024;
    Set visited(kNumElements, 8);

    EXPECT_FALSE(visited.get(0));
    EXPECT_FALSE(visited.get(kNumElements - 1));

    visited.set(0);
    visited.set(17);
    visited.set(kNumElements - 1);

    EXPECT_TRUE(visited.get(0));
    EXPECT_TRUE(visited.get(17));
    EXPECT_TRUE(visited.get(kNumElements - 1));

    visited.set(17);
    EXPECT_TRUE(visited.get(17));
    EXPECT_TRUE(visited.test_and_set(17));
    EXPECT_FALSE(visited.test_and_set(19));
    EXPECT_TRUE(visited.get(19));
    EXPECT_TRUE(visited.test_and_set(19));

    visited.clear();
    EXPECT_FALSE(visited.get(0));
    EXPECT_FALSE(visited.get(17));
    EXPECT_FALSE(visited.get(19));
    EXPECT_FALSE(visited.get(kNumElements - 1));

    EXPECT_FALSE(visited.test_and_set(23));
    EXPECT_TRUE(visited.get(23));
}

TEST(VisitedSetTest, HashBackendSatisfiesContract) {
    expect_basic_visited_set_behavior<HashBasedVisitedSet>();
}

TEST(VisitedSetTest, EpochBackendSatisfiesContract) {
    expect_basic_visited_set_behavior<EpochBasedVisitedSet>();
}

TEST(VisitedSetTest, BackendsRemainBehaviorallyEquivalent) {
    constexpr size_t kNumElements = 4096;
    constexpr size_t kNumOperations = 20000;

    HashBasedVisitedSet hash_visited(kNumElements, 16);
    EpochBasedVisitedSet epoch_visited(kNumElements);
    std::vector<bool> expected(kNumElements, false);
    std::mt19937 generator(42);
    std::uniform_int_distribution<PID> id_distribution(0, kNumElements - 1);

    for (size_t operation = 0; operation < kNumOperations; ++operation) {
        if (operation % 257 == 0) {
            hash_visited.clear();
            epoch_visited.clear();
            std::fill(expected.begin(), expected.end(), false);
        } else {
            const PID id = id_distribution(generator);
            if (operation % 3 == 0) {
                EXPECT_EQ(hash_visited.get(id), expected[id]);
                EXPECT_EQ(epoch_visited.get(id), expected[id]);
            } else if (operation % 3 == 1) {
                EXPECT_EQ(hash_visited.test_and_set(id), expected[id]);
                EXPECT_EQ(epoch_visited.test_and_set(id), expected[id]);
                expected[id] = true;
            } else {
                hash_visited.set(id);
                epoch_visited.set(id);
                expected[id] = true;
            }
        }
    }

    for (PID id = 0; id < kNumElements; ++id) {
        EXPECT_EQ(hash_visited.get(id), expected[id]) << "id=" << id;
        EXPECT_EQ(epoch_visited.get(id), expected[id]) << "id=" << id;
    }
}

// Small tables filled to the load limit, so that probe runs cross the end of the table.
TEST(HashBasedVisitedSetTest, ProbesWrapAndClearKeepsCapacity) {
    HashBasedVisitedSet visited(1024, 1);
    const size_t capacity = rabitqlib::HashBasedVisitedSetTestAccess::capacity(visited);
    std::mt19937 generator(42);
    std::unordered_set<PID> expected;

    for (int round = 0; round < 200; ++round) {
        visited.clear();
        for (PID id : expected) {
            ASSERT_FALSE(visited.get(id)) << "round=" << round << " id=" << id;
        }
        expected.clear();
        while (expected.size() < capacity / 2) {
            const auto id = static_cast<PID>(generator());
            ASSERT_EQ(visited.test_and_set(id), !expected.insert(id).second);
        }
        for (PID id : expected) {
            ASSERT_TRUE(visited.get(id)) << "round=" << round << " id=" << id;
        }
        for (size_t i = 0; i < capacity; ++i) {
            const auto id = static_cast<PID>(generator());
            ASSERT_EQ(visited.get(id), expected.count(id) != 0);
        }
    }
    // clear() resets the load, so reusing the set never grows the table.
    EXPECT_EQ(rabitqlib::HashBasedVisitedSetTestAccess::capacity(visited), capacity);
}

TEST(HashBasedVisitedSetTest, GrowthRehashWraps) {
    std::mt19937 generator(7);
    for (int round = 0; round < 200; ++round) {
        HashBasedVisitedSet visited(1024, 1);
        const size_t capacity = rabitqlib::HashBasedVisitedSetTestAccess::capacity(visited);
        std::vector<PID> ids(capacity / 2 + 1);
        for (PID& id : ids) {
            id = static_cast<PID>(generator());
            visited.set(id);
        }
        ASSERT_GT(rabitqlib::HashBasedVisitedSetTestAccess::capacity(visited), capacity);
        for (PID id : ids) {
            ASSERT_TRUE(visited.get(id)) << "round=" << round << " id=" << id;
        }
    }
}

TEST(HashBasedVisitedSetTest, GrowsAcrossRehashesAndPreservesMembership) {
    HashBasedVisitedSet visited(2048, 1);
    const size_t initial_capacity =
        rabitqlib::HashBasedVisitedSetTestAccess::capacity(visited);

    // Insert far beyond the initial 50% load threshold to force multiple table doublings.
    for (PID id = 0; id < 600; ++id) {
        EXPECT_FALSE(visited.test_and_set(id * 3)) << "id=" << (id * 3);
    }
    EXPECT_GT(
        rabitqlib::HashBasedVisitedSetTestAccess::capacity(visited), initial_capacity
    );

    for (PID id = 0; id < 600; ++id) {
        EXPECT_TRUE(visited.get(id * 3)) << "present id=" << (id * 3);
        EXPECT_TRUE(visited.test_and_set(id * 3)) << "repeat id=" << (id * 3);
        EXPECT_FALSE(visited.get(id * 3 + 1)) << "absent id=" << (id * 3 + 1);
        EXPECT_FALSE(visited.get(id * 3 + 2)) << "absent id=" << (id * 3 + 2);
    }

    // kPidMax must be stored and cleared like any other ID.
    EXPECT_FALSE(visited.test_and_set(rabitqlib::kPidMax));
    EXPECT_TRUE(visited.get(rabitqlib::kPidMax));

    // Copies keep independent membership after growth.
    HashBasedVisitedSet copy(visited);
    visited.clear();
    for (PID id = 0; id < 600; ++id) {
        EXPECT_FALSE(visited.get(id * 3));
        EXPECT_TRUE(copy.get(id * 3));
    }
    EXPECT_FALSE(visited.get(rabitqlib::kPidMax));
    EXPECT_TRUE(copy.get(rabitqlib::kPidMax));
}

TEST(HashBasedVisitedSetTest, ClearsStaleValuesWhenEpochWraps) {
    HashBasedVisitedSet visited(64, 8);
    visited.set(0);
    visited.set(17);
    ASSERT_TRUE(visited.get(0));
    ASSERT_TRUE(visited.get(17));

    // Advance directly to the final uint32_t epoch, mark another ID, and wrap to 0.
    rabitqlib::HashBasedVisitedSetTestAccess::set_epoch(visited, UINT32_MAX);
    EXPECT_FALSE(visited.get(0));
    EXPECT_FALSE(visited.test_and_set(42));
    EXPECT_TRUE(visited.get(42));

    // Wrapping must clear every slot so epoch 1 never resurrects old entries.
    visited.clear();
    EXPECT_FALSE(visited.get(0));
    EXPECT_FALSE(visited.get(17));
    EXPECT_FALSE(visited.get(42));

    EXPECT_FALSE(visited.test_and_set(0));
    EXPECT_TRUE(visited.get(0));
}

TEST(EpochBasedVisitedSetTest, ClearsStaleValuesWhenEpochWraps) {
    EpochBasedVisitedSet visited(4);
    visited.set(0);

    // Construction starts at epoch 1. Advance to the last uint16_t epoch.
    for (size_t epoch = 0; epoch < UINT16_MAX - 1; ++epoch) {
        visited.clear();
    }
    visited.set(1);
    EXPECT_TRUE(visited.get(1));

    // The next clear wraps the counter and must reset all stored stamps.
    visited.clear();
    EXPECT_FALSE(visited.get(0));
    EXPECT_FALSE(visited.get(1));

    visited.set(3);
    EXPECT_TRUE(visited.get(3));
}

}  // namespace
