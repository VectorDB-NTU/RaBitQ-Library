// Searches from several std::threads through a const reference, each with one search
// thread, so no OpenMP region runs. Build with RABITQ_ENABLE_TSAN to check these
// paths for data races (tests/README.md).

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <future>
#include <random>
#include <thread>
#include <utility>
#include <vector>

#include "rabitqlib/core/metric.hpp"
#include "rabitqlib/core/types.hpp"
#include "rabitqlib/fastscan/query.hpp"
#include "rabitqlib/index/detail/buffer.hpp"
#include "rabitqlib/index/detail/visited_set.hpp"
#include "rabitqlib/index/hnsw/hnsw.hpp"
#include "rabitqlib/index/symqg/qg.hpp"
#include "rabitqlib/index/symqg/qg_builder.hpp"
#include "rabitqlib/index/types.hpp"

namespace rabitqlib {
namespace {

constexpr size_t kNumWorkers = 4;
constexpr size_t kRounds = 8;

std::vector<float> random_vectors(size_t count, size_t dim, uint32_t seed) {
    std::mt19937 random(seed);
    std::normal_distribution<float> value;
    std::vector<float> vectors(count * dim);
    for (auto& x : vectors) {
        x = value(random);
    }
    return vectors;
}

// Runs search(worker) on kNumWorkers threads released together; true when every
// call of every thread returned what the serial call returned.
template <class Search>
bool all_workers_match(const Search& search) {
    std::promise<void> start;
    const auto ready = start.get_future().share();
    std::vector<std::thread> workers;
    std::vector<char> matched(kNumWorkers, 0);
    workers.reserve(kNumWorkers);
    for (size_t worker = 0; worker < kNumWorkers; ++worker) {
        workers.emplace_back([&, worker] {
            ready.wait();
            bool ok = true;
            for (size_t round = 0; round < kRounds; ++round) {
                ok = search(worker) && ok;
            }
            matched[worker] = ok ? 1 : 0;
        });
    }
    start.set_value();
    for (auto& worker : workers) {
        worker.join();
    }
    return std::all_of(matched.begin(), matched.end(), [](char ok) { return ok != 0; });
}

TEST(ConcurrentSearchTest, HnswConstSearchesMatchSerialResults) {
    constexpr size_t kCount = 300, kDim = 65, kNumQueries = 12, kTopK = 10, kEf = 40;
    const auto data = random_vectors(kCount, kDim, 7);
    const auto queries = random_vectors(kNumQueries, kDim, 8);
    const std::vector<float> centroid(kDim, 0.0F);
    for (const auto metric : {METRIC_L2, METRIC_IP, METRIC_COSINE}) {
        SCOPED_TRACE(static_cast<int>(metric));
        std::vector<PID> clusters(kCount, 0);
        hnsw::HierarchicalNSW built(kCount, kDim, 4, 8, 64, 42, metric);
        built.construct(1, centroid.data(), kCount, data.data(), clusters.data(), 1);
        const hnsw::HierarchicalNSW& index = built;

        std::vector<Id> expected_ids(kNumQueries * kTopK);
        std::vector<float> expected_distances(expected_ids.size());
        index.search(
            queries.data(),
            kNumQueries,
            kTopK,
            kEf,
            1,
            expected_ids.data(),
            expected_distances.data()
        );
        const auto expected_nested =
            index.search(queries.data(), kNumQueries, kTopK, kEf, 1);

        EXPECT_TRUE(all_workers_match([&](size_t worker) {
            // Workers search the queries in different orders.
            bool ok = true;
            for (size_t step = 0; step < kNumQueries; ++step) {
                const size_t i = (step + worker * 5) % kNumQueries;
                std::vector<Id> ids(kTopK);
                std::vector<float> distances(kTopK);
                index.search(
                    queries.data() + i * kDim,
                    1,
                    kTopK,
                    kEf,
                    1,
                    ids.data(),
                    distances.data()
                );
                ok = ok &&
                     std::equal(ids.begin(), ids.end(), expected_ids.begin() + i * kTopK) &&
                     std::equal(
                         distances.begin(),
                         distances.end(),
                         expected_distances.begin() + i * kTopK
                     );
            }
            return ok && index.search(queries.data(), kNumQueries, kTopK, kEf, 1) ==
                             expected_nested;
        }));
    }
}

TEST(ConcurrentSearchTest, QgConstSingleQuerySearchesMatchSerialResults) {
    constexpr size_t kCount = 200, kDim = 65, kDegree = 32, kNumQueries = 12, kTopK = 10;
    constexpr size_t kEf = 40;
    const auto data = random_vectors(kCount, kDim, 9);
    const auto queries = random_vectors(kNumQueries, kDim, 10);
    for (const auto metric : {METRIC_L2, METRIC_COSINE}) {
        for (const size_t bits : {0U, 4U}) {
            SCOPED_TRACE(::testing::Message() << static_cast<int>(metric) << "/" << bits);
            symqg::QuantizedGraph<float> built(
                kCount, kDim, kDegree, metric, RotatorType::FhtBlockRotator, bits, 42
            );
            symqg::QGBuilder builder(built, 64, data.data(), 1, 42);
            builder.build();
            const symqg::QuantizedGraph<float>& graph = built;

            std::vector<PID> expected_ids(kNumQueries * kTopK);
            std::vector<float> expected_distances(expected_ids.size());
            for (size_t i = 0; i < kNumQueries; ++i) {
                graph.search_batch_with_ef(
                    queries.data() + i * kDim,
                    1,
                    kTopK,
                    expected_ids.data() + i * kTopK,
                    expected_distances.data() + i * kTopK,
                    kEf
                );
            }

            EXPECT_TRUE(all_workers_match([&](size_t worker) {
                std::vector<float> rotated(graph.padded_dim());
                std::vector<float> estimates(graph.degree_bound());
                std::vector<float> lut(graph.padded_dim() * 4);
                BatchQuery<float> batch_query;
                buffer::SearchBuffer<float> search_pool(kEf);
                buffer::SearchBuffer<float> result_pool(kTopK);
                VisitedSet visited(kCount, kCount / 10);
                bool ok = true;
                for (size_t step = 0; step < kNumQueries; ++step) {
                    const size_t i = (step + worker * 5) % kNumQueries;
                    const auto expect = [&](const std::vector<PID>& ids,
                                            const std::vector<float>& distances) {
                        return std::equal(
                                   ids.begin(), ids.end(), expected_ids.begin() + i * kTopK
                               ) &&
                               std::equal(
                                   distances.begin(),
                                   distances.end(),
                                   expected_distances.begin() + i * kTopK
                               );
                    };
                    std::vector<PID> ids(kTopK);
                    std::vector<float> distances(kTopK);
                    graph.search_batch_with_ef(
                        queries.data() + i * kDim,
                        1,
                        kTopK,
                        ids.data(),
                        distances.data(),
                        kEf
                    );
                    ok = expect(ids, distances) && ok;
                    graph.search_with_scratch(
                        queries.data() + i * kDim,
                        kTopK,
                        ids.data(),
                        distances.data(),
                        rotated.data(),
                        estimates.data(),
                        lut.data(),
                        batch_query,
                        search_pool,
                        result_pool,
                        visited
                    );
                    ok = expect(ids, distances) && ok;
                }
                return ok;
            }));
        }
    }
}

}  // namespace
}  // namespace rabitqlib
