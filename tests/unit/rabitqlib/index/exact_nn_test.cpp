#include "rabitqlib/index/detail/exact_nn.hpp"

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <vector>

#include "rabitqlib/index/types.hpp"
#include "rabitqlib/utils/space.hpp"

using namespace rabitqlib;

TEST(IndexTypesTest, PreserveIdentifierAndCandidateRepresentation) {
    static_assert(std::is_same_v<PID, uint32_t>);
    EXPECT_EQ(kPidMax, std::numeric_limits<uint32_t>::max());
    const AnnCandidate<float> candidate(7, 1.5F);
    EXPECT_EQ(candidate.id, 7U);
    EXPECT_EQ(candidate.distance, 1.5F);
}

TEST(ExactNearestNeighborTest, SupportsRequestedWorkerCounts) {
    const std::array<float, 12> data{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    const std::array<float, 3> query{7, 8, 9};
    for (size_t workers : {0U, 1U, 2U, 64U}) {
        EXPECT_EQ(
            exact_nn(data.data(), query.data(), 4, 3, workers, euclidean_sqr<float>), 2U
        );
        EXPECT_EQ(
            exact_nn(data.data(), query.data(), 4, 3, workers, dot_product_dis<float>), 3U
        );
    }
}

TEST(ExactNearestNeighborTest, BreaksTiesByLowestId) {
    // Points 0..999 repeat the same four rows, so the nearest row appears 250 times.
    std::vector<float> data(1000 * 3);
    for (size_t i = 0; i < 1000; ++i) {
        for (size_t k = 0; k < 3; ++k) {
            data[i * 3 + k] = static_cast<float>(((999 - i) % 4) * 3 + k);
        }
    }
    const std::array<float, 3> query{6, 7, 8};
    for (size_t workers : {1U, 4U, 64U}) {
        EXPECT_EQ(
            exact_nn(data.data(), query.data(), 1000, 3, workers, euclidean_sqr<float>), 1U
        );
    }
}
