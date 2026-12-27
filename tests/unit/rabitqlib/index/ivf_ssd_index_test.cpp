#include "rabitqlib/index/ivf_ssd_index.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <future>
#include <limits>
#include <memory>
#include <optional>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <type_traits>
#include <typeinfo>
#include <utility>
#include <vector>

#include "direct_io.hpp"
#include "format2_file.hpp"
#include "ivf_ssd_test_data.hpp"
#include "rabitqlib/clustering/rabitqkmeans.hpp"
#include "rabitqlib/core/metric.hpp"
#include "rabitqlib/index/ivf_ssd/types.hpp"
#include "rabitqlib/index/types.hpp"
#include "rabitqlib/utils/tools.hpp"
#include "temp_file.hpp"

namespace rabitqlib {
namespace {
using ivf_ssd::Routing;
using rabitq_test::file_bytes;
using rabitq_test::same_files;
using rabitq_test::ScratchParent;
using rabitq_test::smallest_fitting_budget;

static_assert(!std::is_copy_constructible_v<IvfSsdIndex>);
static_assert(!std::is_copy_assignable_v<IvfSsdIndex>);
static_assert(std::is_nothrow_move_constructible_v<IvfSsdIndex>);
static_assert(std::is_nothrow_move_assignable_v<IvfSsdIndex>);
static_assert(!std::is_default_constructible_v<IvfSsdIndex>);

constexpr size_t kDim = 100;
constexpr size_t kPaddedDim = 128;
constexpr size_t kNumClusters = 8;
constexpr size_t kNumPoints = 400;

std::vector<float> clustered(size_t num_points, uint32_t seed) {
    return rabitq_test::clustered(num_points, kDim, kNumClusters, seed);
}

IvfSsdOptions options_with(Routing routing, size_t nbits = 9, uint32_t seed = 5) {
    IvfSsdOptions options;
    options.routing = routing;
    options.nbits = nbits;
    options.seed = seed;
    return options;
}

AddOptions threads(size_t num_threads) {
    AddOptions options;
    options.num_threads = num_threads;
    return options;
}

// Throws exactly Error, not a subclass, with exactly this message.
template <typename Error, typename Call>
void expect_error(const Call& call, const std::string& message) {
    try {
        call();
        ADD_FAILURE() << "no exception; expected: " << message;
    } catch (const std::exception& error) {
        EXPECT_EQ(typeid(error), typeid(Error)) << error.what();
        EXPECT_EQ(error.what(), message);
    }
}

TEST(IvfSsdIndexTest, DefaultsFollowTheHeader) {
    const IvfSsdIndex index(kDim, kNumClusters);
    EXPECT_EQ(index.dim(), kDim);
    EXPECT_EQ(index.num_clusters(), kNumClusters);
    EXPECT_EQ(index.nbits(), 9U);
    EXPECT_EQ(index.metric(), METRIC_L2);
    EXPECT_EQ(index.routing(), Routing::IRQ);
    EXPECT_EQ(index.mem_dim(), kPaddedDim);
    EXPECT_EQ(index.num_inner_clusters(), 0U);
    ASSERT_TRUE(index.seed().has_value());
    EXPECT_EQ(index.num_points(), 0U);
    EXPECT_EQ(index.num_stored_points(), 0U);
    EXPECT_FALSE(index.is_trained());

    const auto& cp = index.cp();
    EXPECT_EQ(cp.niter, 10U);
    EXPECT_EQ(cp.max_points_per_centroid, 256U);
    EXPECT_FALSE(cp.spherical);
    EXPECT_EQ(cp.seed, *index.seed());

    const IvfSsdIndex no_count(kDim);
    EXPECT_EQ(no_count.num_clusters(), 0U);

    const IvfSsdOptions options;
    EXPECT_EQ(options.metric, METRIC_L2);
    EXPECT_EQ(options.nbits, 9U);
    EXPECT_EQ(options.routing, Routing::IRQ);
    EXPECT_FALSE(options.mem_dim.has_value());
    EXPECT_FALSE(options.num_inner_clusters.has_value());
    EXPECT_FALSE(options.seed.has_value());
    EXPECT_FALSE(options.memory_budget_bytes.has_value());
    EXPECT_EQ(options.scratch_dir, nullptr);

    const IvfSsdSearchOptions search;
    EXPECT_FALSE(search.nprobe.has_value());
    EXPECT_EQ(search.num_threads, 1U);
    EXPECT_TRUE(search.high_accuracy);
    EXPECT_EQ(search.queue_depth, 16U);
    EXPECT_EQ(search.drain_alpha, 0.4F);
    EXPECT_FALSE(search.inner_nprobe.has_value());

    const IvfSsdLoadOptions load;
    EXPECT_FALSE(load.routing.has_value());
    EXPECT_FALSE(load.num_threads.has_value());
}

TEST(IvfSsdIndexTest, OptionsAreKept) {
    IvfSsdOptions options;
    options.metric = METRIC_IP;
    options.nbits = 32;
    options.routing = Routing::IRQ;
    options.mem_dim = 64;
    options.num_inner_clusters = 3;
    options.seed = 9;
    const IvfSsdIndex index(kDim, kNumClusters, options);
    EXPECT_EQ(index.metric(), METRIC_IP);
    EXPECT_EQ(index.nbits(), 32U);
    EXPECT_EQ(index.mem_dim(), 64U);
    EXPECT_EQ(index.seed(), std::optional<uint32_t>(9));
    EXPECT_EQ(index.cp().seed, 9U);
    EXPECT_TRUE(index.cp().spherical);
    EXPECT_EQ(index.num_inner_clusters(), 0U);  // until trained
}

TEST(IvfSsdIndexTest, UnsetSeedsAreDrawn) {
    // Four equal draws of 32 bits would be a coincidence of probability 2^-96.
    std::set<uint32_t> seeds;
    for (int i = 0; i < 4; ++i) {
        const IvfSsdIndex index(kDim);
        ASSERT_TRUE(index.seed().has_value());
        EXPECT_EQ(index.cp().seed, *index.seed());
        seeds.insert(*index.seed());
    }
    EXPECT_GT(seeds.size(), 1U);
}

TEST(IvfSsdIndexTest, ConstructorRejectsInvalidOptions) {
    const auto rejects = [](size_t dim,
                            std::optional<size_t> num_clusters,
                            const IvfSsdOptions& options,
                            const std::string& message) {
        expect_error<std::invalid_argument>(
            [&] { const IvfSsdIndex index(dim, num_clusters, options); }, message
        );
    };
    const IvfSsdOptions defaults;
    rejects(63, 8, defaults, "dim must be in [64, 65536]");
    rejects(65537, 8, defaults, "dim must be in [64, 65536]");
    rejects(kDim, 0, defaults, "num_clusters must be in [1, 2147483648]");
    rejects(
        kDim, (size_t{1} << 31) + 1, defaults, "num_clusters must be in [1, 2147483648]"
    );

    IvfSsdOptions cosine;
    cosine.metric = METRIC_COSINE;
    rejects(kDim, 8, cosine, "Metric type must be METRIC_L2 or METRIC_IP");
    // The dimension is checked first.
    rejects(10, 8, cosine, "dim must be in [64, 65536]");

    for (const size_t nbits : {size_t{0}, size_t{1}, size_t{10}, size_t{31}, size_t{33}}) {
        IvfSsdOptions options;
        options.nbits = nbits;
        rejects(kDim, 8, options, "nbits must be in [2, 9] or 32");
    }
    for (const uint32_t routing : {0U, 2U, 5U}) {
        IvfSsdOptions options;
        options.routing = static_cast<Routing>(routing);
        rejects(kDim, 8, options, "routing must be Flat, HNSW or IRQ");
    }
    for (const size_t mem_dim : {size_t{0}, size_t{32}, size_t{96}, size_t{192}}) {
        IvfSsdOptions options;
        options.mem_dim = mem_dim;
        rejects(kDim, 8, options, "mem_dim must be a multiple of 64 in [64, 128]");
    }

    IvfSsdOptions flat_inner;
    flat_inner.routing = Routing::Flat;
    flat_inner.num_inner_clusters = 2;
    rejects(kDim, 8, flat_inner, "num_inner_clusters requires IRQ routing");
    IvfSsdOptions inner;
    inner.num_inner_clusters = 0;
    rejects(kDim, 8, inner, "num_inner_clusters must be in [1, num_clusters]");
    inner.num_inner_clusters = 9;
    rejects(kDim, 8, inner, "num_inner_clusters must be in [1, num_clusters]");
    // Without a count, the first add checks it.
    const IvfSsdIndex accepted(kDim, std::nullopt, inner);
    EXPECT_EQ(accepted.num_clusters(), 0U);

    const std::string directory = ::testing::TempDir();
    IvfSsdOptions budget_only;
    budget_only.memory_budget_bytes = 1 << 20;
    rejects(
        kDim, 8, budget_only, "memory_budget_bytes and scratch_dir must be given together"
    );
    IvfSsdOptions directory_only;
    directory_only.scratch_dir = directory.c_str();
    rejects(
        kDim,
        8,
        directory_only,
        "memory_budget_bytes and scratch_dir must be given together"
    );
    IvfSsdOptions zero_budget;
    zero_budget.memory_budget_bytes = 0;
    zero_budget.scratch_dir = directory.c_str();
    rejects(kDim, 8, zero_budget, "memory_budget_bytes must be positive");

    const rabitq_test::TempFile regular("ivf-ssd-not-a-directory");
    std::ofstream(regular.path()) << "x";
    const std::string missing =
        directory + rabitq_test::process_unique("no-such-directory");
    for (const std::string& path : {regular.path(), missing, std::string()}) {
        IvfSsdOptions options;
        options.memory_budget_bytes = 1 << 20;
        options.scratch_dir = path.c_str();
        rejects(kDim, 8, options, "scratch_dir must be an existing directory");
    }
}

TEST(IvfSsdIndexTest, StateErrorsBeforeTraining) {
    const std::vector<float> data = clustered(kNumPoints, 1);
    IvfSsdIndex index(kDim, kNumClusters, options_with(Routing::Flat));
    std::vector<Id> ids(10);
    expect_error<std::logic_error>(
        [&] { index.search(data.data(), 1, 10, ids.data(), nullptr); },
        "IvfSsdIndex must be saved or loaded before search"
    );
    expect_error<std::logic_error>(
        [&] { index.save("unused"); }, "IvfSsdIndex has no points to save; add points first"
    );
    std::vector<PID> cluster_ids(kNumPoints, 0);
    AddOptions with_ids;
    with_ids.cluster_ids = cluster_ids.data();
    expect_error<std::logic_error>(
        [&] { index.add(data.data(), kNumPoints, with_ids); },
        "IvfSsdIndex must be trained before add"
    );
    expect_error<std::logic_error>(
        [&] { index.add(data.data(), 0); }, "IvfSsdIndex must be trained before add"
    );

    const std::string no_count =
        "IvfSsdIndex has no cluster count; give num_clusters to the constructor to train "
        "or set centroids";
    IvfSsdIndex without_count(kDim, std::nullopt, options_with(Routing::IRQ));
    expect_error<std::logic_error>(
        [&] { without_count.train(data.data(), kNumPoints); }, no_count
    );
    expect_error<std::logic_error>(
        [&] { without_count.set_centroids(data.data()); }, no_count
    );
    EXPECT_FALSE(index.is_trained());
}

TEST(IvfSsdIndexTest, TrainAndSetCentroidsCheckTheirInputs) {
    std::vector<float> data = clustered(kNumPoints, 2);
    IvfSsdIndex index(kDim, kNumClusters, options_with(Routing::IRQ));
    expect_error<std::invalid_argument>(
        [&] { index.train(nullptr, kNumPoints); }, "IVF-SSD training data must not be null"
    );
    expect_error<std::invalid_argument>(
        [&] { index.train(data.data(), kNumClusters - 1); },
        "IVF-SSD training needs at least num_clusters points"
    );
    data[5 * kDim] = std::numeric_limits<float>::quiet_NaN();
    expect_error<std::invalid_argument>(
        [&] { index.train(data.data(), kNumPoints); },
        "IVF-SSD training data must contain only finite values"
    );
    data[5 * kDim] = 1e30F;
    expect_error<std::invalid_argument>(
        [&] { index.train(data.data(), kNumPoints); },
        "IVF-SSD training data exceeds the safe float32 coordinate range"
    );

    expect_error<std::invalid_argument>(
        [&] { index.set_centroids(nullptr); }, "IVF-SSD centroids must not be null"
    );
    std::vector<float> centroids = clustered(kNumClusters, 3);
    centroids[3] = std::numeric_limits<float>::infinity();
    expect_error<std::invalid_argument>(
        [&] { index.set_centroids(centroids.data()); },
        "IVF-SSD centroids must contain only finite values"
    );
    EXPECT_FALSE(index.is_trained());
    EXPECT_EQ(index.num_inner_clusters(), 0U);
}

TEST(IvfSsdIndexTest, FirstAddChecksItsPoints) {
    const std::vector<float> data = clustered(kNumPoints, 5);
    IvfSsdIndex index(kDim, kNumClusters, options_with(Routing::Flat));
    expect_error<std::invalid_argument>(
        [&] { index.add(data.data(), kNumClusters - 1); },
        "the first add trains the index and needs at least num_clusters rows; expected at "
        "least 8, got shape (7, 100)"
    );
    expect_error<std::invalid_argument>(
        [&] { index.add(static_cast<const float*>(nullptr), 5); },
        "IvfSsdIndex add data must not be null"
    );
    expect_error<std::invalid_argument>(
        [&] { index.add(static_cast<const uint8_t*>(nullptr), 5); },
        "IvfSsdIndex add data must not be null"
    );

    // Without a count, the first add chooses one and checks the inner cluster count.
    IvfSsdOptions options = options_with(Routing::IRQ);
    options.num_inner_clusters = 3;
    IvfSsdIndex chooses(kDim, std::nullopt, options);
    expect_error<std::invalid_argument>(
        [&] { chooses.add(data.data(), kNumPoints); },
        "num_inner_clusters must be at most num_clusters, which the first add chose as 1"
    );
    EXPECT_FALSE(chooses.is_trained());
    EXPECT_EQ(chooses.num_clusters(), 0U);
}

TEST(IvfSsdIndexTest, FailedFirstAddLeavesTheIndexUntrainedAndEmpty) {
    std::vector<float> data = clustered(kNumPoints, 6);
    data[(kNumPoints - 1) * kDim] = std::numeric_limits<float>::quiet_NaN();
    for (const std::optional<size_t> num_clusters :
         {std::optional<size_t>(kNumClusters), std::optional<size_t>()}) {
        IvfSsdIndex index(kDim, num_clusters, options_with(Routing::Flat));
        expect_error<std::invalid_argument>(
            [&] { index.add(data.data(), kNumPoints); },
            "IVF-SSD training data must contain only finite values"
        );
        EXPECT_FALSE(index.is_trained());
        EXPECT_EQ(index.num_clusters(), num_clusters.value_or(0));
        EXPECT_EQ(index.num_stored_points(), 0U);
        EXPECT_EQ(index.num_points(), 0U);
    }
}

TEST(IvfSsdIndexTest, MovedIndexKeepsItsState) {
    IvfSsdOptions options = options_with(Routing::HNSW, 4, 17);
    options.metric = METRIC_IP;
    IvfSsdIndex index(kDim, kNumClusters, options);
    index.cp().niter = 3;
    IvfSsdIndex moved(std::move(index));
    EXPECT_EQ(moved.routing(), Routing::HNSW);
    EXPECT_EQ(moved.nbits(), 4U);
    EXPECT_EQ(moved.metric(), METRIC_IP);
    EXPECT_EQ(moved.seed(), std::optional<uint32_t>(17));
    EXPECT_EQ(moved.cp().niter, 3U);
    IvfSsdIndex assigned(kDim);
    assigned = std::move(moved);
    EXPECT_EQ(assigned.num_clusters(), kNumClusters);
    EXPECT_EQ(assigned.cp().niter, 3U);
}

// Saved indexes

struct Results {
    std::vector<Id> ids;
    std::vector<float> distances;
};

Results search(
    const IvfSsdIndex& index,
    const std::vector<float>& queries,
    size_t k,
    const IvfSsdSearchOptions& options
) {
    const size_t num_queries = queries.size() / kDim;
    Results results{std::vector<Id>(num_queries * k), std::vector<float>(num_queries * k)};
    index.search(
        queries.data(),
        num_queries,
        k,
        results.ids.data(),
        results.distances.data(),
        options
    );
    return results;
}

IvfSsdSearchOptions every_cluster(const IvfSsdIndex& index) {
    IvfSsdSearchOptions options;
    options.nprobe = index.num_clusters();
    options.drain_alpha = 1.0F;
    return options;
}

TEST(IvfSsdIndexTest, PointCountsFollowTheLifecycle) {
    RABITQ_SKIP_WITHOUT_DIRECT_IO();
    const std::vector<float> data = clustered(kNumPoints, 7);
    IvfSsdIndex index(kDim, kNumClusters, options_with(Routing::Flat, 32));
    EXPECT_EQ(index.add(data.data(), 150, threads(2)), 0);
    EXPECT_TRUE(index.is_trained());
    EXPECT_EQ(index.num_points(), 0U);
    EXPECT_EQ(index.num_stored_points(), 150U);
    EXPECT_EQ(index.add(data.data() + (150 * kDim), 250, threads(2)), 150);
    EXPECT_EQ(index.add(data.data(), 0), 400);
    EXPECT_EQ(index.num_stored_points(), 400U);
    expect_error<std::logic_error>(
        [&] { index.train(data.data(), kNumPoints); },
        "IvfSsdIndex cannot be trained once it stores points"
    );
    expect_error<std::logic_error>(
        [&] { index.set_centroids(data.data()); },
        "IvfSsdIndex cannot be trained once it stores points"
    );
    // Every add takes the element type of the first.
    const std::vector<uint8_t> bytes(kDim, 7);
    expect_error<std::invalid_argument>(
        [&] { index.add(bytes.data(), 1); },
        "IVF-SSD add data is uint8, but earlier adds were float32"
    );
    EXPECT_EQ(index.num_stored_points(), 400U);

    const rabitq_test::TempFile temp("ivf-ssd-index-counts");
    index.save(temp.path().c_str(), 2);
    EXPECT_EQ(index.num_points(), 400U);
    EXPECT_EQ(index.num_stored_points(), 400U);
    const IvfSsdIndex loaded = IvfSsdIndex::load(temp.path().c_str());
    EXPECT_EQ(loaded.num_points(), 400U);
}

TEST(IvfSsdIndexTest, IndexIsStaticAfterSaveOrLoad) {
    RABITQ_SKIP_WITHOUT_DIRECT_IO();
    const std::vector<float> data = clustered(kNumPoints, 8);
    IvfSsdIndex index(kDim, kNumClusters, options_with(Routing::Flat));
    index.add(data.data(), kNumPoints);
    const rabitq_test::TempFile temp("ivf-ssd-index-static");
    expect_error<std::invalid_argument>(
        [&] { index.save(""); }, "filename must not be empty"
    );
    expect_error<std::invalid_argument>(
        [&] { index.save(nullptr); }, "filename must not be empty"
    );
    index.save(temp.path().c_str());
    IvfSsdIndex loaded = IvfSsdIndex::load(temp.path().c_str());
    for (IvfSsdIndex* stored : {&index, &loaded}) {
        const std::string message = "IvfSsdIndex is static after save or load";
        expect_error<std::logic_error>(
            [&] { stored->train(data.data(), kNumPoints); }, message
        );
        expect_error<std::logic_error>(
            [&] { stored->set_centroids(data.data()); }, message
        );
        expect_error<std::logic_error>([&] { stored->add(data.data(), 1); }, message);
        expect_error<std::logic_error>([&] { stored->save(temp.path().c_str()); }, message);
    }
    expect_error<std::invalid_argument>(
        [&] { static_cast<void>(IvfSsdIndex::load("")); }, "filename must not be empty"
    );
    IvfSsdLoadOptions bad_routing;
    bad_routing.routing = static_cast<Routing>(2);
    expect_error<std::invalid_argument>(
        [&] { static_cast<void>(IvfSsdIndex::load(temp.path().c_str(), bad_routing)); },
        "routing must be Flat, HNSW or IRQ"
    );
}

TEST(IvfSsdIndexTest, SearchChecksItsArguments) {
    RABITQ_SKIP_WITHOUT_DIRECT_IO();
    const std::vector<float> data = clustered(kNumPoints, 9);
    IvfSsdIndex index(kDim, kNumClusters, options_with(Routing::Flat));
    index.add(data.data(), kNumPoints);
    const rabitq_test::TempFile temp("ivf-ssd-index-search-args");
    index.save(temp.path().c_str());
    std::vector<Id> ids(20);
    std::vector<float> distances(20);
    const auto rejects = [&](size_t k,
                             const IvfSsdSearchOptions& options,
                             const std::string& message) {
        expect_error<std::invalid_argument>(
            [&] { index.search(data.data(), 1, k, ids.data(), distances.data(), options); },
            message
        );
    };
    const IvfSsdSearchOptions defaults;
    rejects(0, defaults, "k must be between 1 and 2^31");
    rejects((size_t{1} << 31) + 1, defaults, "k must be between 1 and 2^31");
    IvfSsdSearchOptions options;
    options.nprobe = 0;
    rejects(10, options, "nprobe must be at least 1; leave it unset for the default");
    options = {};
    options.inner_nprobe = 0;
    rejects(10, options, "inner_nprobe must be at least 1; leave it unset for the default");
    for (const size_t depth : {size_t{0}, size_t{201}}) {
        options = {};
        options.queue_depth = depth;
        rejects(10, options, "queue_depth must be in [1, 200]");
    }
    for (const float alpha :
         {-0.1F,
          1.1F,
          std::numeric_limits<float>::quiet_NaN(),
          std::numeric_limits<float>::infinity()}) {
        options = {};
        options.drain_alpha = alpha;
        rejects(10, options, "drain_alpha must be in [0, 1]");
    }
    // An empty batch writes nothing and needs no outputs.
    index.search(nullptr, 0, 10, nullptr, nullptr);
    expect_error<std::invalid_argument>(
        [&] { index.search(data.data(), 1, 10, nullptr, nullptr); },
        "IvfSsdIndex search ids must not be null"
    );
    expect_error<std::invalid_argument>(
        [&] { index.search(nullptr, 1, 10, ids.data(), nullptr); },
        "IvfSsdIndex search queries must not be null"
    );
    std::vector<float> query(data.begin(), data.begin() + kDim);
    query[3] = std::numeric_limits<float>::quiet_NaN();
    expect_error<std::invalid_argument>(
        [&] { index.search(query.data(), 1, 10, ids.data(), nullptr); },
        "IvfSsdIndex search queries must contain only finite values"
    );
    for (const float alpha : {0.0F, 1.0F}) {
        for (const size_t depth : {size_t{1}, size_t{200}}) {
            options = {};
            options.drain_alpha = alpha;
            options.queue_depth = depth;
            options.nprobe = 1000;
            index.search(data.data(), 2, 10, ids.data(), distances.data(), options);
            EXPECT_NE(ids[0], kNoId);
        }
    }
}

TEST(IvfSsdIndexTest, SaveAndLoadKeepSettingsSeedAndResults) {
    RABITQ_SKIP_WITHOUT_DIRECT_IO();
    // Request every point so I/O order cannot affect pruning.
    const std::vector<float> data = clustered(kNumPoints, 11);
    const std::vector<float> queries = clustered(5, 12);
    for (const Routing routing : {Routing::Flat, Routing::HNSW, Routing::IRQ}) {
        IvfSsdOptions options = options_with(routing, 2, 21);
        options.metric = METRIC_IP;
        IvfSsdIndex index(kDim, kNumClusters, options);
        index.add(data.data(), kNumPoints, threads(2));
        const rabitq_test::TempFile temp("ivf-ssd-index-round-trip");
        index.save(temp.path().c_str(), 2);
        const IvfSsdIndex loaded = IvfSsdIndex::load(temp.path().c_str());
        EXPECT_EQ(loaded.dim(), kDim);
        EXPECT_EQ(loaded.num_clusters(), kNumClusters);
        EXPECT_EQ(loaded.nbits(), 2U);
        EXPECT_EQ(loaded.metric(), METRIC_IP);
        EXPECT_EQ(loaded.routing(), routing);
        EXPECT_EQ(loaded.mem_dim(), kPaddedDim);
        EXPECT_EQ(loaded.num_inner_clusters(), index.num_inner_clusters());
        EXPECT_EQ(loaded.seed(), std::optional<uint32_t>(21));
        EXPECT_EQ(loaded.cp().seed, 21U);
        EXPECT_TRUE(loaded.cp().spherical);
        EXPECT_TRUE(loaded.is_trained());
        const Results expected = search(index, queries, kNumPoints, every_cluster(index));
        const Results actual = search(loaded, queries, kNumPoints, every_cluster(loaded));
        EXPECT_EQ(actual.ids, expected.ids);
        EXPECT_EQ(actual.distances, expected.distances);
    }
}

TEST(IvfSsdIndexTest, ConcurrentSearchesMatchASerialSearch) {
    RABITQ_SKIP_WITHOUT_DIRECT_IO();
    constexpr size_t kCallers = 4;
    // Request every point so I/O order cannot affect pruning.
    const std::vector<float> data = clustered(kNumPoints, 31);
    const std::vector<float> queries = clustered(8, 32);
    IvfSsdIndex built(kDim, kNumClusters, options_with(Routing::IRQ));
    built.add(data.data(), kNumPoints, threads(2));
    const rabitq_test::TempFile temp("ivf-ssd-index-concurrent");
    built.save(temp.path().c_str(), 2);

    // The order in which reads finish decides the order of equal distances.
    const auto sorted_rows = [](const Results& results) {
        std::vector<std::tuple<size_t, float, Id>> rows;
        rows.reserve(results.ids.size());
        for (size_t i = 0; i < results.ids.size(); ++i) {
            rows.emplace_back(i / kNumPoints, results.distances[i], results.ids[i]);
        }
        std::sort(rows.begin(), rows.end());
        return rows;
    };
    const Results expected = search(built, queries, kNumPoints, every_cluster(built));
    const auto expected_rows = sorted_rows(expected);

    // The first searches of the loaded index already run concurrently.
    const IvfSsdIndex index = IvfSsdIndex::load(temp.path().c_str());
    std::promise<void> start;
    const std::shared_future<void> ready = start.get_future().share();
    std::vector<char> matched(kCallers, 0);
    std::vector<std::thread> callers;
    callers.reserve(kCallers);
    for (size_t caller = 0; caller < kCallers; ++caller) {
        callers.emplace_back([&, caller] {
            IvfSsdSearchOptions options = every_cluster(index);
            options.num_threads = 1 + (caller % 2);
            options.queue_depth = caller < 2 ? 4 : 16;
            ready.wait();
            bool ok = true;
            for (size_t round = 0; round < 4; ++round) {
                const Results actual = search(index, queries, kNumPoints, options);
                ok = ok && actual.distances == expected.distances &&
                     sorted_rows(actual) == expected_rows;
            }
            matched[caller] = ok ? 1 : 0;
        });
    }
    start.set_value();
    for (std::thread& caller : callers) {
        caller.join();
    }
    EXPECT_EQ(matched, std::vector<char>(kCallers, 1));
}

TEST(IvfSsdIndexTest, SearchFindsTheTrueNeighbours) {
    RABITQ_SKIP_WITHOUT_DIRECT_IO();
    // Even with exact reranking, an overestimated lower bound can prune a true neighbor.
    constexpr size_t kTopK = 10;
    const std::vector<float> data = clustered(kNumPoints, 16);
    std::vector<float> queries(data.begin(), data.begin() + (12 * kDim));
    std::mt19937 rng(17);
    std::normal_distribution<float> noise(0.0F, 0.3F);
    for (float& value : queries) {
        value += noise(rng);
    }
    const size_t num_queries = queries.size() / kDim;
    for (const MetricType metric : {METRIC_L2, METRIC_IP}) {
        std::vector<std::vector<double>> exact(
            num_queries, std::vector<double>(kNumPoints)
        );
        for (size_t q = 0; q < num_queries; ++q) {
            for (size_t i = 0; i < kNumPoints; ++i) {
                double sum = 0.0;
                for (size_t d = 0; d < kDim; ++d) {
                    const double a = queries[(q * kDim) + d];
                    const double b = data[(i * kDim) + d];
                    sum += metric == METRIC_L2 ? (a - b) * (a - b) : a * b;
                }
                exact[q][i] = metric == METRIC_L2 ? sum : 1.0 - sum;
            }
        }
        for (const Routing routing : {Routing::Flat, Routing::HNSW, Routing::IRQ}) {
            for (const size_t nbits : {size_t{32}, size_t{9}}) {
                SCOPED_TRACE(
                    "metric " + std::to_string(metric) + " routing " +
                    std::to_string(static_cast<uint32_t>(routing)) + " nbits " +
                    std::to_string(nbits)
                );
                IvfSsdOptions options = options_with(routing, nbits);
                options.metric = metric;
                options.mem_dim = 64;
                IvfSsdIndex index(kDim, kNumClusters, options);
                index.add(data.data(), kNumPoints, threads(2));
                const rabitq_test::TempFile temp("ivf-ssd-index-neighbours");
                index.save(temp.path().c_str(), 2);
                IvfSsdSearchOptions search_options = every_cluster(index);
                search_options.num_threads = 2;
                const Results results = search(index, queries, kTopK, search_options);
                size_t found = 0;
                for (size_t q = 0; q < num_queries; ++q) {
                    std::vector<double> sorted = exact[q];
                    std::nth_element(
                        sorted.begin(), sorted.begin() + (kTopK - 1), sorted.end()
                    );
                    const double kth = sorted[kTopK - 1];
                    for (size_t r = 0; r < kTopK; ++r) {
                        const Id id = results.ids[(q * kTopK) + r];
                        ASSERT_GE(id, 0);
                        ASSERT_LT(id, static_cast<Id>(kNumPoints));
                        const double distance = exact[q][static_cast<size_t>(id)];
                        found += distance <= kth ? 1 : 0;
                        if (nbits == 32) {
                            EXPECT_NEAR(
                                results.distances[(q * kTopK) + r],
                                distance,
                                1e-4 * (1.0 + std::fabs(distance))
                            );
                        }
                    }
                }
                const double recall =
                    static_cast<double>(found) / static_cast<double>(num_queries * kTopK);
                EXPECT_GE(recall, nbits == 32 ? 0.95 : 0.9);
            }
        }
    }
}

TEST(IvfSsdIndexTest, FirstAddTrainsLikeTrainThenAdd) {
    RABITQ_SKIP_WITHOUT_DIRECT_IO();
    const std::vector<float> data = clustered(kNumPoints, 13);
    for (const MetricType metric : {METRIC_L2, METRIC_IP}) {
        IvfSsdOptions options = options_with(Routing::Flat, 9, 7);
        options.metric = metric;
        IvfSsdIndex implicit(kDim, kNumClusters, options);
        IvfSsdIndex explicit_train(kDim, kNumClusters, options);
        implicit.add(data.data(), kNumPoints, threads(1));
        explicit_train.train(data.data(), kNumPoints, 1);
        explicit_train.add(data.data(), kNumPoints, threads(1));
        const rabitq_test::TempFile first("ivf-ssd-index-implicit");
        const rabitq_test::TempFile second("ivf-ssd-index-explicit");
        implicit.save(first.path().c_str(), 1);
        explicit_train.save(second.path().c_str(), 1);
        EXPECT_EQ(file_bytes(first.path()), file_bytes(second.path()));
        EXPECT_EQ(file_bytes(first.path() + ".ssd"), file_bytes(second.path() + ".ssd"));
    }
}

TEST(IvfSsdIndexTest, FirstAddWithoutCountChoosesOnePer1024) {
    RABITQ_SKIP_WITHOUT_DIRECT_IO();
    const std::vector<float> data = clustered(2049, 14);
    IvfSsdIndex index(kDim, std::nullopt, options_with(Routing::Flat));
    EXPECT_EQ(index.add(data.data(), 2049), 0);
    EXPECT_EQ(index.num_clusters(), 3U);
    EXPECT_EQ(index.num_stored_points(), 2049U);
    expect_error<std::logic_error>(
        [&] { index.add(data.data(), 1); },
        "IvfSsdIndex chose num_clusters in its first add; give num_clusters to the "
        "constructor to add in batches"
    );
    expect_error<std::logic_error>(
        [&] { index.train(data.data(), 2049); },
        "IvfSsdIndex cannot be trained once it stores points"
    );
    const rabitq_test::TempFile temp("ivf-ssd-index-chosen-count");
    index.save(temp.path().c_str());
    EXPECT_EQ(IvfSsdIndex::load(temp.path().c_str()).num_clusters(), 3U);
}

TEST(IvfSsdIndexTest, Uint8FirstAddTrainsOnTheSameSampleAsFloat) {
    RABITQ_SKIP_WITHOUT_DIRECT_IO();
    // Equal values as float32 and as uint8 give equal centers.
    const std::vector<float> data = clustered(kNumPoints, 15);
    std::vector<uint8_t> bytes(data.size());
    std::vector<float> integers(data.size());
    for (size_t i = 0; i < data.size(); ++i) {
        const float value =
            std::fmin(255.0F, std::fmax(0.0F, std::round(128.0F + 25.0F * data[i])));
        bytes[i] = static_cast<uint8_t>(value);
        integers[i] = value;
    }
    const IvfSsdOptions options = options_with(Routing::Flat, 9, 3);
    IvfSsdIndex from_floats(kDim, kNumClusters, options);
    IvfSsdIndex from_bytes(kDim, kNumClusters, options);
    from_floats.cp().max_points_per_centroid = 20;
    from_bytes.cp().max_points_per_centroid = 20;
    from_floats.add(integers.data(), kNumPoints, threads(1));
    from_bytes.add(bytes.data(), kNumPoints, threads(1));
    const rabitq_test::TempFile first("ivf-ssd-index-floats");
    const rabitq_test::TempFile second("ivf-ssd-index-bytes");
    from_floats.save(first.path().c_str(), 1);
    from_bytes.save(second.path().c_str(), 1);
    const auto centers = [](const std::string& path) {
        return rabitq_test::read_format2_section(
            path,
            index_detail::format2::IndexKind::IvfSsd,
            rabitq_test::kIvfSsdSections,
            1026
        );
    };
    EXPECT_EQ(centers(first.path()), centers(second.path()));
}

// Adds and saves, in memory and under a budget

std::vector<float> cluster_means(const std::vector<float>& data) {
    return rabitq_test::cluster_means(data, kDim, kNumClusters);
}

void build_in_batches(
    const IvfSsdOptions& options,
    const std::vector<float>& means,
    const std::vector<float>& data,
    const std::vector<size_t>& batches,
    const std::string& path
) {
    IvfSsdIndex index(kDim, kNumClusters, options);
    index.set_centroids(means.data());
    size_t first = 0;
    for (const size_t batch : batches) {
        EXPECT_EQ(index.add(data.data() + (first * kDim), batch), static_cast<Id>(first));
        first += batch;
    }
    index.save(path.c_str());
}

IvfSsdOptions budgeted(IvfSsdOptions options, size_t budget, const ScratchParent& scratch) {
    options.memory_budget_bytes = budget;
    options.scratch_dir = scratch.path().c_str();
    return options;
}

bool is_budget_error(const std::invalid_argument& error) {
    return std::string(error.what()).rfind("memory_budget_bytes cannot hold", 0) == 0;
}

// Find the minimum budget for the full build, within 1 KiB.
size_t smallest_budget(
    const IvfSsdOptions& options,
    const std::vector<float>& means,
    const std::vector<float>& data,
    const std::vector<size_t>& batches,
    const ScratchParent& scratch
) {
    const rabitq_test::TempFile temp("ivf-ssd-index-budget-probe");
    return smallest_fitting_budget([&](size_t budget) {
        try {
            build_in_batches(
                budgeted(options, budget, scratch), means, data, batches, temp.path()
            );
            return true;
        } catch (const std::invalid_argument& error) {
            EXPECT_TRUE(is_budget_error(error)) << error.what();
            return false;
        }
    });
}

TEST(IvfSsdIndexTest, RecordsDoNotDependOnBatchSizes) {
    RABITQ_SKIP_WITHOUT_DIRECT_IO();
    const std::vector<float> data = clustered(kNumPoints, 21);
    const std::vector<float> means = cluster_means(data);
    for (const size_t nbits : {size_t{9}, size_t{32}}) {
        IvfSsdOptions options = options_with(Routing::Flat, nbits);
        options.mem_dim = 64;
        const rabitq_test::TempFile whole("ivf-ssd-index-one-batch");
        const rabitq_test::TempFile parts("ivf-ssd-index-batches");
        build_in_batches(options, means, data, {kNumPoints}, whole.path());
        build_in_batches(options, means, data, {7, 13, kNumPoints - 20}, parts.path());
        EXPECT_TRUE(same_files(whole.path(), parts.path())) << nbits;
    }
}

TEST(IvfSsdIndexTest, FastQuantizationIsAppliedAndDeterministic) {
    RABITQ_SKIP_WITHOUT_DIRECT_IO();
    const std::vector<float> data = clustered(kNumPoints, 30);
    const std::vector<float> means = cluster_means(data);
    const auto build = [&](bool fast, size_t num_threads, const std::string& path) {
        IvfSsdIndex index(kDim, kNumClusters, options_with(Routing::Flat, 9));
        index.set_centroids(means.data());
        AddOptions options = threads(num_threads);
        options.fast_quantization = fast;
        index.add(data.data(), kNumPoints, options);
        index.save(path.c_str());
    };
    const rabitq_test::TempFile standard("ivf-ssd-index-standard-add");
    const rabitq_test::TempFile fast_one("ivf-ssd-index-fast-add-1");
    const rabitq_test::TempFile fast_two("ivf-ssd-index-fast-add-2");
    build(false, 1, standard.path());
    build(true, 1, fast_one.path());
    build(true, 2, fast_two.path());
    EXPECT_FALSE(same_files(standard.path(), fast_one.path()));
    EXPECT_TRUE(same_files(fast_one.path(), fast_two.path()));
}

TEST(IvfSsdIndexTest, FailedAddLeavesTheIndexUnchanged) {
    RABITQ_SKIP_WITHOUT_DIRECT_IO();
    const std::vector<float> data = clustered(3 * kNumPoints, 23);
    const std::vector<float> means = cluster_means(data);
    IvfSsdOptions options = options_with(Routing::Flat, 9);
    const rabitq_test::TempFile expected("ivf-ssd-index-unfailed");
    build_in_batches(options, means, data, {kNumPoints}, expected.path());

    // A cluster ID out of range in the last row.
    {
        IvfSsdIndex index(kDim, kNumClusters, options);
        index.set_centroids(means.data());
        index.add(data.data(), 100);
        std::vector<PID> cluster_ids(kNumPoints - 100, 0);
        cluster_ids.back() = kNumClusters;
        AddOptions with_ids;
        with_ids.cluster_ids = cluster_ids.data();
        expect_error<std::invalid_argument>(
            [&] { index.add(data.data() + (100 * kDim), kNumPoints - 100, with_ids); },
            "IVF-SSD cluster ID is out of range"
        );
        EXPECT_EQ(index.num_stored_points(), 100U);
        index.add(data.data() + (100 * kDim), kNumPoints - 100);
        const rabitq_test::TempFile temp("ivf-ssd-index-after-bad-ids");
        index.save(temp.path().c_str());
        EXPECT_TRUE(same_files(temp.path(), expected.path()));
    }

    // Exhaust the budget after part of the second batch has reached disk.
    const ScratchParent scratch("ivf-ssd-index-rollback");
    const size_t budget = smallest_budget(options, means, data, {kNumPoints}, scratch);
    IvfSsdIndex index(kDim, kNumClusters, budgeted(options, budget, scratch));
    index.set_centroids(means.data());
    index.add(data.data(), kNumPoints);
    try {
        index.add(data.data() + (kNumPoints * kDim), 2 * kNumPoints);
        ADD_FAILURE() << "the budget held twice the points it was sized for";
    } catch (const std::invalid_argument& error) {
        EXPECT_TRUE(is_budget_error(error)) << error.what();
    }
    EXPECT_EQ(index.num_stored_points(), kNumPoints);
    EXPECT_EQ(index.num_points(), 0U);
    const rabitq_test::TempFile temp("ivf-ssd-index-after-budget");
    index.save(temp.path().c_str());
    EXPECT_TRUE(same_files(temp.path(), expected.path()));
    EXPECT_EQ(scratch.num_entries(), 0U);
}

TEST(IvfSsdIndexTest, AddChecksTheBuffersOfADefaultSave) {
    // A budget below the page buffers of a default save fails the add, not the save.
    const std::vector<float> data = clustered(kNumPoints, 24);
    const ScratchParent scratch("ivf-ssd-index-reserve");
    const size_t budget = default_threads() * (size_t{2} << 20);
    IvfSsdIndex index(
        kDim, kNumClusters, budgeted(options_with(Routing::Flat), budget, scratch)
    );
    index.set_centroids(cluster_means(data).data());
    try {
        index.add(data.data(), kNumPoints);
        ADD_FAILURE() << "the add ignored the save workers' buffers";
    } catch (const std::invalid_argument& error) {
        EXPECT_TRUE(is_budget_error(error)) << error.what();
    }
    EXPECT_EQ(index.num_stored_points(), 0U);
}

TEST(IvfSsdIndexTest, FailedSaveAfterWritingBeganLeavesATrainedIndexWithoutPoints) {
    RABITQ_SKIP_WITHOUT_DIRECT_IO();
    // The main file is written last and has no room behind this link.
    if (!std::filesystem::exists("/dev/full")) {
        GTEST_SKIP() << "needs /dev/full";
    }
    const std::vector<float> data = clustered(kNumPoints, 25);
    const std::vector<float> means = cluster_means(data);
    const IvfSsdOptions options = options_with(Routing::Flat, 32);
    const rabitq_test::TempFile expected("ivf-ssd-index-save-reference");
    build_in_batches(options, means, data, {kNumPoints}, expected.path());
    const ScratchParent scratch("ivf-ssd-index-save-failure");
    const rabitq_test::TempFile full("ivf-ssd-index-full");
    std::filesystem::create_symlink("/dev/full", full.path());

    // Under a budget, save consumes the records as it writes them.
    IvfSsdIndex index(kDim, kNumClusters, budgeted(options, size_t{1} << 40, scratch));
    index.set_centroids(means.data());
    index.add(data.data(), kNumPoints);
    EXPECT_THROW(index.save(full.path().c_str()), std::runtime_error);
    EXPECT_TRUE(index.is_trained());
    EXPECT_EQ(index.num_stored_points(), 0U);
    EXPECT_EQ(index.num_points(), 0U);
    EXPECT_EQ(scratch.num_entries(), 0U);
    EXPECT_EQ(index.add(data.data(), kNumPoints), 0);
    const rabitq_test::TempFile retried("ivf-ssd-index-save-retried");
    index.save(retried.path().c_str());
    EXPECT_TRUE(same_files(retried.path(), expected.path()));

    // In memory, the same failure leaves every point.
    IvfSsdIndex in_memory(kDim, kNumClusters, options);
    in_memory.set_centroids(means.data());
    in_memory.add(data.data(), kNumPoints);
    EXPECT_THROW(in_memory.save(full.path().c_str()), std::runtime_error);
    EXPECT_EQ(in_memory.num_stored_points(), kNumPoints);
    const rabitq_test::TempFile second("ivf-ssd-index-save-second");
    in_memory.save(second.path().c_str());
    EXPECT_TRUE(same_files(second.path(), expected.path()));
    EXPECT_FALSE(std::filesystem::exists(full.path() + ".ssd"));

    // The points can also be added again when the first add chose the cluster count.
    IvfSsdIndex inferred(kDim, std::nullopt, budgeted(options, size_t{1} << 40, scratch));
    inferred.add(data.data(), kNumPoints);
    EXPECT_THROW(inferred.save(full.path().c_str()), std::runtime_error);
    EXPECT_EQ(inferred.add(data.data(), kNumPoints), 0);
    const rabitq_test::TempFile third("ivf-ssd-index-save-third");
    inferred.save(third.path().c_str());
    EXPECT_EQ(IvfSsdIndex::load(third.path().c_str()).num_points(), kNumPoints);
}

TEST(IvfSsdIndexTest, FailedSaveBeforeWritingLeavesTheIndexUnchanged) {
    RABITQ_SKIP_WITHOUT_DIRECT_IO();
    const std::vector<float> data = clustered(kNumPoints, 26);
    const std::vector<float> means = cluster_means(data);
    const IvfSsdOptions options = options_with(Routing::Flat, 9);
    const rabitq_test::TempFile expected("ivf-ssd-index-unwritten-reference");
    build_in_batches(options, means, data, {kNumPoints}, expected.path());
    const ScratchParent scratch("ivf-ssd-index-unwritten-scratch");
    const std::string missing = scratch.path() + "/no-such-directory/";
    const rabitq_test::TempFile directory("ivf-ssd-index-unwritten-directory");
    std::filesystem::create_directory(directory.path());
    for (const bool with_budget : {false, true}) {
        IvfSsdIndex index(
            kDim,
            kNumClusters,
            with_budget ? budgeted(options, size_t{1} << 40, scratch) : options
        );
        index.set_centroids(means.data());
        index.add(data.data(), kNumPoints);
        try {
            index.save((missing + "index").c_str());
            ADD_FAILURE() << "a save into a missing directory succeeded";
        } catch (const std::exception& error) {
            // The .ssd file is created first, under a temporary name.
            const std::string message = error.what();
            const std::string prefix = "IVF-SSD cannot create " + missing;
            const std::string suffix = ": No such file or directory";
            EXPECT_EQ(typeid(error), typeid(std::runtime_error)) << message;
            ASSERT_GT(message.size(), prefix.size() + suffix.size()) << message;
            EXPECT_EQ(message.substr(0, prefix.size()), prefix);
            EXPECT_EQ(message.substr(message.size() - suffix.size()), suffix);
        }
        expect_error<std::runtime_error>(
            [&] { index.save(directory.path().c_str()); },
            "IVF-SSD cannot open index file for writing: " + directory.path()
        );
        EXPECT_EQ(index.num_stored_points(), kNumPoints);
        const rabitq_test::TempFile temp("ivf-ssd-index-unwritten");
        index.save(temp.path().c_str());
        EXPECT_TRUE(same_files(temp.path(), expected.path())) << with_budget;
    }
}

TEST(IvfSsdIndexTest, ScratchDirectoryIsCopied) {
    // Mutating the caller's string must not redirect scratch files.
    const std::vector<float> data = clustered(kNumPoints, 40);
    const ScratchParent scratch("ivf-ssd-index-scratch-copy");
    std::string directory = scratch.path();
    IvfSsdOptions options = options_with(Routing::Flat);
    options.memory_budget_bytes = size_t{1} << 40;
    options.scratch_dir = directory.c_str();
    IvfSsdIndex index(kDim, kNumClusters, options);
    directory.assign(directory.size(), 'x');
    EXPECT_EQ(index.add(data.data(), kNumPoints), 0);
    EXPECT_EQ(scratch.num_entries(), 1U);
}

TEST(IvfSsdIndexTest, SaveReplacesBothFiles) {
    RABITQ_SKIP_WITHOUT_DIRECT_IO();
    const std::vector<float> first = clustered(kNumPoints, 28);
    const std::vector<float> second = clustered(kNumPoints / 2, 29);
    const IvfSsdOptions options = options_with(Routing::Flat, 9);
    const rabitq_test::TempFile expected("ivf-ssd-index-replacement");
    build_in_batches(
        options, cluster_means(second), second, {kNumPoints / 2}, expected.path()
    );
    const rabitq_test::TempFile temp("ivf-ssd-index-replaced");
    build_in_batches(options, cluster_means(first), first, {kNumPoints}, temp.path());
    build_in_batches(options, cluster_means(second), second, {kNumPoints / 2}, temp.path());
    EXPECT_TRUE(same_files(temp.path(), expected.path()));
    EXPECT_EQ(IvfSsdIndex::load(temp.path().c_str()).num_points(), kNumPoints / 2);
}

TEST(IvfSsdIndexTest, RepeatedSingleThreadedBuildsProduceIdenticalFiles) {
    RABITQ_SKIP_WITHOUT_DIRECT_IO();
    const std::vector<float> data = clustered(kNumPoints, 36);
    for (const MetricType metric : {METRIC_L2, METRIC_IP}) {
        for (const Routing routing : {Routing::Flat, Routing::HNSW, Routing::IRQ}) {
            std::vector<std::unique_ptr<rabitq_test::TempFile>> files;
            for (const char* name :
                 {"ivf-ssd-index-first-save", "ivf-ssd-index-second-save"}) {
                files.push_back(std::make_unique<rabitq_test::TempFile>(name));
                IvfSsdOptions options = options_with(routing, 9, 41);
                options.metric = metric;
                IvfSsdIndex index(kDim, kNumClusters, options);
                index.train(data.data(), kNumPoints, 1);
                index.add(data.data(), kNumPoints, threads(1));
                index.save(files.back()->path().c_str(), 1);
            }
            EXPECT_TRUE(same_files(files[0]->path(), files[1]->path()))
                << metric << " " << static_cast<uint32_t>(routing);
        }
    }
}

TEST(IvfSsdIndexTest, BudgetTooSmallForAClusterThrowsBeforeWriting) {
    RABITQ_SKIP_WITHOUT_DIRECT_IO();
    // Cluster 0 holds half the points. The minimum budget for add leaves too little
    // room to save that cluster.
    const std::vector<float> data = clustered(kNumPoints, 38);
    const std::vector<float> means = cluster_means(data);
    std::vector<PID> cluster_ids(kNumPoints);
    for (size_t i = 0; i < kNumPoints; ++i) {
        cluster_ids[i] = i % 2 == 0 ? 0 : static_cast<PID>(i % kNumClusters);
    }
    AddOptions with_ids;
    with_ids.cluster_ids = cluster_ids.data();
    const IvfSsdOptions options = options_with(Routing::Flat, 9);
    const ScratchParent scratch("ivf-ssd-index-cluster-budget");
    const auto adds_within = [&](size_t budget) {
        IvfSsdIndex index(kDim, kNumClusters, budgeted(options, budget, scratch));
        index.set_centroids(means.data());
        try {
            index.add(data.data(), kNumPoints, with_ids);
        } catch (const std::invalid_argument& error) {
            EXPECT_TRUE(is_budget_error(error)) << error.what();
            return false;
        }
        return true;
    };
    const size_t budget = smallest_fitting_budget(adds_within);

    IvfSsdIndex index(kDim, kNumClusters, budgeted(options, budget, scratch));
    index.set_centroids(means.data());
    index.add(data.data(), kNumPoints, with_ids);
    const rabitq_test::TempFile temp("ivf-ssd-index-cluster-too-large");
    const std::string prefix = "memory_budget_bytes cannot hold cluster 0 of " +
                               std::to_string(kNumPoints / 2) + " points at save: ";
    try {
        index.save(temp.path().c_str());
        ADD_FAILURE() << "save took a cluster larger than its group memory";
    } catch (const std::exception& error) {
        EXPECT_EQ(typeid(error), typeid(std::invalid_argument)) << error.what();
        EXPECT_EQ(std::string(error.what()).rfind(prefix, 0), 0U) << error.what();
    }
    EXPECT_FALSE(std::filesystem::exists(temp.path()));
    EXPECT_FALSE(std::filesystem::exists(temp.path() + ".ssd"));
    EXPECT_EQ(index.num_stored_points(), kNumPoints);
    EXPECT_EQ(index.num_points(), 0U);
    EXPECT_EQ(scratch.num_entries(), 1U);
}

}  // namespace
}  // namespace rabitqlib
