#include "symqg/pipnn.hpp"

#include <gtest/gtest.h>
#include <omp.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

#include "rabitqlib/core/metric.hpp"
#include "rabitqlib/index/types.hpp"
#include "rabitqlib/utils/space.hpp"
#include "symqg/pipnn_internal.hpp"

namespace rabitqlib::symqg::detail {
namespace {
TEST(QgPipnnTest, DenseDistancesMatchReference) {
    constexpr size_t kCount = 1024, kDim = 65;
    std::vector<float> data(kCount * kDim);
    for (size_t i = 0; i < data.size(); ++i) {
        data[i] = std::sin(static_cast<float>(i) * 0.17F);
    }
    ScratchPool scratch(kCount, kDim, 2);
    // Reuse each worker's slice with changing matrix shapes, including the
    // largest leaf, and check both distance conventions against scalar doubles.
    for (size_t worker : {0U, 1U}) {
        auto work = scratch.worker(worker);
        for (size_t num_points : {33U, 1024U, 257U}) {
            Bucket ids(num_points);
            std::iota(ids.begin(), ids.end(), PID{0});
            gather(data.data(), kDim, ids, work);
            for (auto metric : {METRIC_L2, METRIC_IP}) {
                pairwise(work, num_points, kDim, metric);
                for (size_t i = 0; i < num_points; ++i) {
                    for (size_t j = 0; j <= i; ++j) {
                        double expected = 0;
                        for (size_t d = 0; d < kDim; ++d) {
                            const double a = data[i * kDim + d], b = data[j * kDim + d];
                            expected += metric == METRIC_L2 ? (a - b) * (a - b) : -a * b;
                        }
                        EXPECT_NEAR(work.distances[i * num_points + j], expected, 5e-5);
                    }
                }
            }
        }
    }
}

TEST(QgPipnnTest, LocalSeedRetainsNearestNeighborsAndValidIds) {
    constexpr size_t kCount = 97, kDim = 65;
    std::vector<float> data(kCount * kDim);
    for (size_t i = 0; i < data.size(); ++i) {
        data[i] = std::sin(static_cast<float>(i) * 0.13F);
    }
    for (auto metric : {METRIC_L2, METRIC_IP}) {
        const auto seed = build_initial_graph(data.data(), kCount, kDim, 32, metric, 2);
        ASSERT_EQ(seed.offsets.size(), kCount + 1);
        ASSERT_EQ(seed.offsets.front(), 0U);
        ASSERT_EQ(seed.offsets.back(), seed.neighbors.size());
        for (size_t i = 0; i < kCount; ++i) {
            std::vector<PID> row(
                seed.neighbors.begin() + static_cast<ptrdiff_t>(seed.offsets[i]),
                seed.neighbors.begin() + static_cast<ptrdiff_t>(seed.offsets[i + 1])
            );
            ASSERT_FALSE(row.empty());
            ASSERT_LE(row.size(), 32U);
            std::sort(row.begin(), row.end());
            EXPECT_EQ(std::unique(row.begin(), row.end()), row.end());
            EXPECT_EQ(std::find(row.begin(), row.end(), i), row.end());
            EXPECT_LT(row.back(), kCount);
            float best = std::numeric_limits<float>::max();
            PID nearest = 0;
            for (PID j = 0; j < kCount; ++j) {
                if (i == j) {
                    continue;
                }
                const float distance =
                    metric == METRIC_L2
                        ? euclidean_sqr<float>(
                              data.data() + i * kDim, data.data() + j * kDim, kDim
                          )
                        : dot_product_dis<float>(
                              data.data() + i * kDim, data.data() + j * kDim, kDim
                          );
                if (distance < best) {
                    best = distance;
                    nearest = j;
                }
            }
            EXPECT_NE(std::find(row.begin(), row.end(), nearest), row.end());
        }
    }
}

// Triangles of unit vectors, each in its own three dimensions: the angles AB, BC and AC
// are about 10, 8 and 14 degrees. The rows of A and C drop the edge AC, because B is closer
// to its other end, and B keeps both neighbors.
TEST(QgPipnnTest, PruningDropsOnlyTheLongestEdgeUnderEveryMetric) {
    constexpr size_t kGroups = 11, kCount = 3 * kGroups, kDim = 3 * kGroups;
    const double degree = std::acos(-1.0) / 180;
    std::vector<float> data(kCount * kDim);
    for (size_t group = 0; group < kGroups; ++group) {
        const auto set = [&](size_t point, double from_a, double direction) {
            float* row = data.data() + (3 * group + point) * kDim + 3 * group;
            row[0] = static_cast<float>(std::cos(from_a * degree));
            row[1] = static_cast<float>(
                std::sin(from_a * degree) * std::cos(direction * degree)
            );
            row[2] = static_cast<float>(
                std::sin(from_a * degree) * std::sin(direction * degree)
            );
        };
        set(0, 0, 0);
        set(1, 10, 0);
        set(2, 14, 33);
    }
    for (auto metric : {METRIC_L2, METRIC_IP}) {
        const auto seed = build_initial_graph(data.data(), kCount, kDim, 32, metric, 1);
        for (size_t i = 0; i < kCount; ++i) {
            SCOPED_TRACE(
                ::testing::Message() << (metric == METRIC_L2 ? "l2/" : "ip/") << i
            );
            std::vector<PID> row(
                seed.neighbors.begin() + static_cast<ptrdiff_t>(seed.offsets[i]),
                seed.neighbors.begin() + static_cast<ptrdiff_t>(seed.offsets[i + 1])
            );
            std::sort(row.begin(), row.end());
            const PID a = static_cast<PID>(i - i % 3);
            const std::vector<PID> expected =
                i % 3 == 1 ? std::vector<PID>{a, a + 2} : std::vector<PID>{a + 1};
            EXPECT_EQ(row, expected);
        }
    }
}

// Collinear groups of one large vector A and two small ones B and C, each group along
// its own axis. A has the largest inner product with B, but C is much closer to B than
// to A, so B must keep both.
TEST(QgPipnnTest, InnerProductPruningKeepsCloseNeighborBesideLargeVector) {
    constexpr size_t kGroups = 11, kCount = 3 * kGroups;
    std::vector<float> data(kCount * kGroups);
    for (size_t group = 0; group < kGroups; ++group) {
        float* a = data.data() + 3 * group * kGroups;
        a[group] = 10.0F;
        a[kGroups + group] = 1.0F;
        a[2 * kGroups + group] = 0.9F;
    }
    const auto seed = build_initial_graph(data.data(), kCount, kGroups, 32, METRIC_IP, 1);
    for (PID a = 0; a < kCount; a += 3) {
        SCOPED_TRACE(a);
        std::vector<PID> row(
            seed.neighbors.begin() + static_cast<ptrdiff_t>(seed.offsets[a + 1]),
            seed.neighbors.begin() + static_cast<ptrdiff_t>(seed.offsets[a + 2])
        );
        std::sort(row.begin(), row.end());
        EXPECT_EQ(row, (std::vector<PID>{a, a + 2}));
    }
}

TEST(QgPipnnTest, LocalNeighborsMatchExactReferenceAndGlobalIdTies) {
    constexpr size_t kDim = 65;
    std::mt19937 generator(719);
    std::uniform_int_distribution<int> coordinate(-8, 8);
    for (size_t num_points : {2U, 3U, 17U, 65U, 1024U}) {
        std::vector<float> data(num_points * kDim);
        Bucket ids(num_points);
        std::iota(ids.begin(), ids.end(), PID{0});
        std::shuffle(ids.begin(), ids.end(), generator);
        ScratchPool scratch(num_points, kDim, 1);
        auto work = scratch.worker(0);
        for (bool ties : {false, true}) {
            std::generate(data.begin(), data.end(), [&] {
                return ties ? 1.0F : static_cast<float>(coordinate(generator));
            });
            for (auto metric : {METRIC_L2, METRIC_IP}) {
                SCOPED_TRACE(
                    ::testing::Message() << num_points << "/" << ties << "/" << metric
                );
                gather(data.data(), kDim, ids, work);
                pairwise(work, num_points, kDim, metric);
                select_local_neighbors(ids, work);
                ASSERT_EQ(work.candidates.size(), 2 * num_points);
                for (size_t i = 0; i < num_points; ++i) {
                    std::vector<std::pair<float, PID>> reference;
                    reference.reserve(num_points - 1);
                    for (PID target = 0; target < num_points; ++target) {
                        if (target == ids[i]) {
                            continue;
                        }
                        double distance = 0;
                        for (size_t d = 0; d < kDim; ++d) {
                            const double a = data[ids[i] * kDim + d];
                            const double b = data[target * kDim + d];
                            distance += metric == METRIC_L2 ? (a - b) * (a - b) : -a * b;
                        }
                        reference.emplace_back(static_cast<float>(distance), target);
                    }
                    std::sort(reference.begin(), reference.end());
                    for (size_t j = 0; j < std::min(size_t{2}, reference.size()); ++j) {
                        EXPECT_EQ(work.candidates[2 * i + j], reference[j]);
                    }
                    if (num_points == 2) {
                        EXPECT_EQ(work.candidates[2 * i + 1].second, kPidMax);
                    }
                }
            }
        }
    }
}

TEST(QgPipnnTest, OverlappingPartitionsTerminateForDuplicateVectors) {
    constexpr size_t kCount = 1100, kDim = 7;
    std::vector<float> data(kCount * kDim, 0.5F);
    ScratchPool scratch(kCount, kDim, 2);
    auto leaves = cluster(data.data(), kCount, kDim, METRIC_L2, 2, scratch);
    std::vector<size_t> memberships(kCount, 0);
    for (auto& leaf : leaves) {
        EXPECT_LE(leaf.size(), kLeafSize);
        std::sort(leaf.begin(), leaf.end());
        EXPECT_EQ(std::unique(leaf.begin(), leaf.end()), leaf.end());
        for (PID id : leaf) {
            ASSERT_LT(id, kCount);
            ++memberships[id];
        }
    }
    for (size_t membership : memberships) {
        EXPECT_GE(membership, 1U);
        EXPECT_LE(membership, 30U);
    }
}

TEST(QgPipnnTest, PreservesCallerThreadCount) {
    const int previous = omp_get_max_threads();
    std::vector<float> data(65 * 65, 0.5F);
    const size_t requested = previous == 1 ? 2 : 1;
    build_initial_graph(data.data(), 65, 65, 32, METRIC_L2, requested);
    EXPECT_EQ(omp_get_max_threads(), previous);
}

TEST(QgPipnnTest, RejectsInvalidConfiguration) {
    std::vector<float> data(33 * 7, 0);
    EXPECT_THROW(build_initial_graph(nullptr, 33, 7, 32), std::invalid_argument);
    EXPECT_THROW(build_initial_graph(data.data(), 33, 0, 32), std::invalid_argument);
    EXPECT_THROW(build_initial_graph(data.data(), 33, 7, 16), std::invalid_argument);
    EXPECT_THROW(build_initial_graph(data.data(), 32, 7, 32), std::invalid_argument);
}

TEST(QgPipnnTest, RootTileTailAndRecursiveBucketsCoverDuplicateInputs) {
    constexpr size_t kCount = 4097, kDim = 7;
    std::vector<float> data(kCount * kDim, 0.5F);
    for (size_t threads : {1U, 2U}) {
        ScratchPool scratch(kCount, kDim, threads);
        auto leaves = cluster(data.data(), kCount, kDim, METRIC_L2, threads, scratch);
        std::vector<size_t> memberships(kCount, 0);
        for (auto& leaf : leaves) {
            EXPECT_LE(leaf.size(), kLeafSize);
            std::sort(leaf.begin(), leaf.end());
            EXPECT_EQ(std::unique(leaf.begin(), leaf.end()), leaf.end());
            for (PID id : leaf) {
                ASSERT_LT(id, kCount);
                ++memberships[id];
            }
        }
        for (size_t membership : memberships) {
            EXPECT_GE(membership, 1U);
            EXPECT_LE(membership, 30U);
        }
    }
}

TEST(QgPipnnTest, RootTilesPreservePartitionsAcrossThreadCounts) {
    constexpr size_t kDim = 65;
    std::mt19937 generator(817);
    // Integer coordinates keep these dot products exact on every SIMD backend.
    std::uniform_int_distribution<int> uniform(-8, 8);
    // Exercise partial tiles on either side of the original 2048-row boundary.
    for (size_t num_points : {1025U, 2049U, 4097U}) {
        std::vector<float> data(num_points * kDim);
        std::generate(data.begin(), data.end(), [&] {
            return static_cast<float>(uniform(generator));
        });
        for (auto metric : {METRIC_L2, METRIC_IP}) {
            ScratchPool serial_scratch(num_points, kDim, 1);
            const auto expected =
                cluster(data.data(), num_points, kDim, metric, 1, serial_scratch);
            for (size_t threads : {2U, 4U}) {
                SCOPED_TRACE(
                    ::testing::Message() << num_points << "/" << metric << "/" << threads
                );
                ScratchPool scratch(num_points, kDim, threads);
                const auto actual =
                    cluster(data.data(), num_points, kDim, metric, threads, scratch);
                EXPECT_EQ(actual, expected);
            }
        }
    }
}

TEST(QgPipnnTest, OneRowRootTileGivesTheSameGraphOnAnyThreadCount) {
    // Permutations of one vector have equal norms, so rounding decides their leaders
    // and hash bits. The last root tile of 2049 rows holds one row, which Eigen
    // multiplies on its matrix-vector path; that row must get the same tile, and
    // so the same rounding, for every worker count.
    constexpr size_t kCount = 2049, kDim = 64;
    std::mt19937 rng(1);
    std::normal_distribution<float> normal;
    std::vector<float> base(kDim);
    std::generate(base.begin(), base.end(), [&] { return normal(rng); });
    std::vector<float> data(kCount * kDim, 0.37F);
    std::vector<size_t> order(kDim);
    for (size_t id = 0; id + 1 < kCount; ++id) {
        std::iota(order.begin(), order.end(), size_t{0});
        std::shuffle(order.begin(), order.end(), rng);
        for (size_t k = 0; k < kDim; ++k) {
            data[id * kDim + k] = base[order[k]];
        }
    }
    for (auto metric : {METRIC_L2, METRIC_IP}) {
        const auto serial = build_initial_graph(data.data(), kCount, kDim, 32, metric, 1);
        for (size_t threads : {2U, 3U, 4U}) {
            SCOPED_TRACE(
                ::testing::Message() << static_cast<int>(metric) << "/" << threads
            );
            const auto parallel =
                build_initial_graph(data.data(), kCount, kDim, 32, metric, threads);
            EXPECT_EQ(parallel.offsets, serial.offsets);
            EXPECT_EQ(parallel.neighbors, serial.neighbors);
        }
    }
}

TEST(QgPipnnTest, SketchesAreTheSameOnAnyThreadCount) {
    // The last root tile of 2049 rows holds one row, which Eigen multiplies on its
    // matrix-vector path, rounding differently at this dimension; every row must get
    // the same tile, and so the same rounding, for every worker count.
    constexpr size_t kCount = 2049, kDim = 128;
    std::mt19937 rng(2);
    std::normal_distribution<float> normal;
    std::vector<float> data(kCount * kDim);
    std::generate(data.begin(), data.end(), [&] { return normal(rng); });
    const auto serial = sketch(data.data(), kCount, kDim, 1);
    for (size_t workers : {2U, 3U, 4U}) {
        SCOPED_TRACE(workers);
        const auto parallel = sketch(data.data(), kCount, kDim, workers);
        ASSERT_EQ(parallel.size(), serial.size());
        EXPECT_EQ(
            std::memcmp(
                parallel.data(),
                serial.data(),
                static_cast<size_t>(serial.size()) * sizeof(float)
            ),
            0
        );
    }
}

TEST(QgPipnnTest, TiedDistancesGiveTheSameGraphOnAnyThreadCount) {
    // Coordinates in {-1, 0, 1} and repeated rows give many equal distances, so the
    // candidate rows must not keep whichever tied candidate a worker merged first.
    constexpr size_t kCount = 4096, kDim = 64;
    std::mt19937 rng(5);
    std::uniform_int_distribution<int> coordinate(-1, 1);
    std::vector<float> data(kCount * kDim);
    for (size_t id = 0; id < kCount; id += 2) {
        for (size_t k = 0; k < kDim; ++k) {
            data[id * kDim + k] = data[(id + 1) * kDim + k] =
                static_cast<float>(coordinate(rng));
        }
    }
    for (auto metric : {METRIC_L2, METRIC_IP}) {
        SCOPED_TRACE(static_cast<int>(metric));
        const auto serial = build_initial_graph(data.data(), kCount, kDim, 32, metric, 1);
        for (int repeat = 0; repeat < 3; ++repeat) {
            const auto parallel =
                build_initial_graph(data.data(), kCount, kDim, 32, metric, 16);
            EXPECT_EQ(parallel.offsets, serial.offsets) << repeat;
            EXPECT_EQ(parallel.neighbors, serial.neighbors) << repeat;
        }
    }
}

}  // namespace
}  // namespace rabitqlib::symqg::detail
