#include "ivf_ssd/search.hpp"

#include <gtest/gtest.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "common/search_buffer.hpp"
#include "direct_io.hpp"
#include "ivf_ssd/aio.hpp"
#include "ivf_ssd/codec.hpp"
#include "ivf_ssd/layout.hpp"
#include "ivf_ssd/routing.hpp"
#include "ivf_ssd_test_access.hpp"
#include "ivf_ssd_test_data.hpp"
#include "rabitqlib/core/encoder.hpp"
#include "rabitqlib/core/rotator.hpp"
#include "rabitqlib/core/types.hpp"
#include "rabitqlib/fastscan/data_layout.hpp"
#include "rabitqlib/fastscan/pack_codes.hpp"
#include "rabitqlib/utils/memory.hpp"
#include "rabitqlib/utils/space.hpp"
#include "rabitqlib/utils/tools.hpp"
#include "temp_file.hpp"

namespace rabitqlib::ivf_ssd::detail {
namespace {

constexpr size_t kTopK = 10;
constexpr float kInfinity = std::numeric_limits<float>::infinity();

using PageBuffer = std::vector<char, memory::AlignedAllocator<char, kPageBytes>>;

using rabitq_test::metric_name;
using rabitq_test::routing_name;

// Result buffer, pruning threshold, pending pages and settings

TEST(IvfSsdSearchTest, ResultBufferMatchesSearchBuffer) {
    std::mt19937 rng(3);
    // Use few distinct distances to force ties.
    std::uniform_int_distribution<int> value(0, 15);
    for (const size_t capacity : {size_t{1}, size_t{3}, size_t{10}}) {
        SCOPED_TRACE("capacity " + std::to_string(capacity));
        buffer::SearchBuffer<float> reference(capacity);
        ResultBuffer<uint32_t> narrow;
        ResultBuffer<uint64_t> wide;
        narrow.reset(capacity);
        wide.reset(capacity);
        for (uint32_t id = 0; id < 300; ++id) {
            const float distance = 0.5F * static_cast<float>(value(rng));
            reference.insert(id, distance);
            narrow.insert(id, distance);
            wide.insert(id, distance);
            ASSERT_EQ(narrow.size(), reference.size());
            ASSERT_EQ(wide.size(), reference.size());
            ASSERT_EQ(narrow.is_full(), reference.is_full());
            ASSERT_EQ(narrow.top_dist(), reference.top_dist());
            ASSERT_EQ(wide.top_dist(), reference.top_dist());
            for (size_t i = 0; i < reference.size(); ++i) {
                ASSERT_EQ(narrow.id(i), reference.data()[i].id) << "insert " << id;
                ASSERT_EQ(narrow.distance(i), reference.data()[i].distance);
                ASSERT_EQ(wide.id(i), reference.data()[i].id);
                ASSERT_EQ(wide.distance(i), reference.data()[i].distance);
            }
        }
        narrow.reset(capacity);
        EXPECT_EQ(narrow.size(), 0U);
        EXPECT_EQ(narrow.top_dist(), std::numeric_limits<float>::max());
        narrow.insert(7, 100.0F);
        EXPECT_EQ(narrow.id(0), 7U);
    }
}

TEST(IvfSsdSearchTest, PruningThresholdUsesRoundedRank) {
    constexpr float kMax = std::numeric_limits<float>::max();
    ResultBuffer<uint32_t> results;
    results.reset(5);
    EXPECT_EQ(pruning_threshold(results, 5, 0.5F), kMax);
    for (uint32_t i = 0; i < 4; ++i) {
        results.insert(i, static_cast<float>(i + 1));
    }
    // Pruning starts only when the buffer fills.
    EXPECT_EQ(pruning_threshold(results, 5, 0.2F), kMax);
    results.insert(4, 5.0F);
    // alpha * k = 2.5 rounds to rank 3.
    EXPECT_EQ(pruning_threshold(results, 5, 0.5F), 3.0F);
    EXPECT_EQ(pruning_threshold(results, 5, 0.4F), 2.0F);
    // At least rank 1, at most rank k.
    EXPECT_EQ(pruning_threshold(results, 5, 0.0F), 1.0F);
    EXPECT_EQ(pruning_threshold(results, 5, 0.99F), 5.0F);
    EXPECT_EQ(pruning_threshold(results, 5, 1.0F), 5.0F);

    // When k exceeds the point count, cap the rank at the last available result.
    ResultBuffer<uint64_t> small;
    small.reset(3);
    for (uint64_t i = 0; i < 3; ++i) {
        small.insert(i, static_cast<float>(i + 1));
    }
    EXPECT_EQ(pruning_threshold(small, 10, 0.5F), 3.0F);
    EXPECT_EQ(pruning_threshold(small, 10, 0.2F), 2.0F);
    EXPECT_EQ(pruning_threshold(small, 10, 0.1F), 1.0F);
}

// Reference queue ordered by lower bound, newest first on ties.
class PendingModel {
   public:
    void insert(uint32_t slot, float bound) {
        const auto position =
            std::find_if(entries_.begin(), entries_.end(), [&](const auto& entry) {
                return !(entry.second < bound);
            });
        entries_.insert(position, {slot, bound});
    }
    uint32_t pop_front() {
        const uint32_t slot = entries_.front().first;
        entries_.erase(entries_.begin());
        return slot;
    }
    std::vector<uint32_t> prune_above(float threshold) {
        std::vector<uint32_t> pruned;
        std::vector<std::pair<uint32_t, float>> kept;
        for (const auto& entry : entries_) {
            if (entry.second > threshold) {
                pruned.push_back(entry.first);
            } else {
                kept.push_back(entry);
            }
        }
        entries_ = kept;
        return pruned;
    }
    [[nodiscard]] size_t size() const { return entries_.size(); }

   private:
    std::vector<std::pair<uint32_t, float>> entries_;
};

TEST(IvfSsdSearchTest, PendingPagesKeepNewestFirstAmongEqualKeys) {
    PendingPages pending;
    pending.reset();
    EXPECT_TRUE(pending.empty());
    pending.insert(1, 1.0F);
    pending.insert(2, 0.5F);
    pending.insert(3, 1.0F);
    pending.insert(4, 1.0F);
    pending.insert(5, 2.0F);
    ASSERT_EQ(pending.size(), 5U);
    PendingPages copy = pending;
    std::vector<uint32_t> order;
    while (!copy.empty()) {
        order.push_back(copy.front());
        copy.pop_front();
    }
    EXPECT_EQ(order, (std::vector<uint32_t>{2, 4, 3, 1, 5}));

    // Pruning drops bounds above the threshold; an equal bound stays.
    std::vector<uint32_t> pruned;
    pending.prune_above(1.0F, pruned);
    EXPECT_EQ(pruned, (std::vector<uint32_t>{5}));
    pending.prune_above(0.75F, pruned);
    EXPECT_EQ(pruned, (std::vector<uint32_t>{5, 4, 3, 1}));
    ASSERT_EQ(pending.size(), 1U);
    EXPECT_EQ(pending.front(), 2U);
    pending.pop_front();
    EXPECT_TRUE(pending.empty());
    pending.insert(7, 3.0F);
    pruned.clear();
    pending.prune_above(1.0F, pruned);
    EXPECT_EQ(pruned, (std::vector<uint32_t>{7}));
    EXPECT_TRUE(pending.empty());

    // Compacting consumed entries (at least 256 and half the storage) keeps the rest.
    PendingModel model;
    for (uint32_t slot = 0; slot < 1000; ++slot) {
        const auto bound = static_cast<float>(slot % 50);
        pending.insert(slot, bound);
        model.insert(slot, bound);
    }
    for (size_t step = 0; step < 700; ++step) {
        ASSERT_EQ(pending.front(), model.pop_front()) << "step " << step;
        pending.pop_front();
    }
    for (uint32_t slot = 1000; slot < 1100; ++slot) {
        const auto bound = static_cast<float>(slot % 7);
        pending.insert(slot, bound);
        model.insert(slot, bound);
    }
    ASSERT_EQ(pending.size(), model.size());
    while (!pending.empty()) {
        ASSERT_EQ(pending.front(), model.pop_front());
        pending.pop_front();
    }

    std::mt19937 rng(21);
    std::uniform_int_distribution<int> operation(0, 9);
    std::uniform_int_distribution<int> bound(0, 40);
    pending.reset();
    model = PendingModel();
    uint32_t next_slot = 0;
    for (size_t step = 0; step < 20000; ++step) {
        const int choice = operation(rng);
        if (choice < 6 || model.size() == 0) {
            const float value = 0.25F * static_cast<float>(bound(rng));
            pending.insert(next_slot, value);
            model.insert(next_slot, value);
            ++next_slot;
        } else if (choice < 9) {
            ASSERT_FALSE(pending.empty());
            ASSERT_EQ(pending.front(), model.pop_front()) << "step " << step;
            pending.pop_front();
        } else {
            const float threshold = 0.25F * static_cast<float>(bound(rng));
            pruned.clear();
            pending.prune_above(threshold, pruned);
            ASSERT_EQ(pruned, model.prune_above(threshold)) << "step " << step;
        }
        ASSERT_EQ(pending.size(), model.size());
    }
    while (!pending.empty()) {
        ASSERT_EQ(pending.front(), model.pop_front());
        pending.pop_front();
    }
}

TEST(IvfSsdSearchTest, QuerySettingsResolveTheDefaults) {
    IvfSsdSearchOptions options;
    options.drain_alpha = 0.25F;
    options.queue_depth = 7;
    options.high_accuracy = false;
    options.num_threads = 1;
    QuerySettings settings = resolve_query_settings(options, 10, 5, 1);
    EXPECT_EQ(settings.k, 10U);
    EXPECT_EQ(settings.nprobe, 1U);
    EXPECT_EQ(settings.inner_nprobe, 1U);
    EXPECT_EQ(settings.queue_depth, 7U);
    EXPECT_EQ(settings.drain_alpha, 0.25F);
    EXPECT_FALSE(settings.high_accuracy);
    EXPECT_EQ(settings.num_workers, 1U);
    // num_clusters / 16, rounded, at least 1.
    EXPECT_EQ(resolve_query_settings(options, 1, 1, 7).nprobe, 1U);
    EXPECT_EQ(resolve_query_settings(options, 1, 1, 24).nprobe, 2U);
    EXPECT_EQ(resolve_query_settings(options, 1, 1, 23).nprobe, 1U);
    settings = resolve_query_settings(options, 1, 1, 1000);
    EXPECT_EQ(settings.nprobe, 63U);
    EXPECT_EQ(settings.inner_nprobe, 32U);
    // Cap nprobe at the cluster count and keep an explicit inner_nprobe.
    options.nprobe = 5000;
    options.inner_nprobe = 3;
    settings = resolve_query_settings(options, 1, 1, 1000);
    EXPECT_EQ(settings.nprobe, 1000U);
    EXPECT_EQ(settings.inner_nprobe, 3U);
    // Workers: the resolved thread count, at most one per query.
    options.num_threads = 4;
    EXPECT_EQ(
        resolve_query_settings(options, 1, 2, 10).num_workers,
        std::min<size_t>(2, resolve_num_threads(4))
    );
    options.num_threads = 0;
    EXPECT_EQ(
        resolve_query_settings(options, 1, 1000, 10).num_workers,
        std::min<size_t>(1000, resolve_num_threads(0))
    );
}

// O_DIRECT files and the asynchronous I/O context

// Tag each page with its number and fill the rest with that number modulo 251.
PageBuffer make_pages(size_t num_pages) {
    PageBuffer pages(num_pages * kPageBytes);
    for (size_t page = 0; page < num_pages; ++page) {
        char* bytes = pages.data() + (page * kPageBytes);
        std::memset(bytes, static_cast<int>(page % 251), kPageBytes);
        const uint64_t value = page;
        std::memcpy(bytes, &value, sizeof(value));
    }
    return pages;
}

void write_file(const std::string& path, const PageBuffer& bytes) {
    DirectWriter writer(path);
    writer.write_at(bytes.data(), bytes.size(), 0);
    writer.close();
}

TEST(IvfSsdSearchTest, DirectFilesWriteAndReadAlignedPages) {
    RABITQ_SKIP_WITHOUT_DIRECT_IO();
    const rabitq_test::TempFile file("ivf_ssd_search_pages.ssd");
    constexpr size_t kPages = 64;
    const PageBuffer pages = make_pages(kPages);
    {
        DirectWriter writer(file.path());
        // Disjoint ranges may be written concurrently.
        std::vector<std::thread> threads;
        for (size_t part = 0; part < 4; ++part) {
            threads.emplace_back([&writer, &pages, part] {
                const size_t first = part * (kPages / 4) * kPageBytes;
                EXPECT_NO_THROW(
                    writer.write_at(pages.data() + first, (kPages / 4) * kPageBytes, first)
                );
            });
        }
        for (std::thread& thread : threads) {
            thread.join();
        }
        writer.close();
    }
    const DirectFile reader(file.path());
    EXPECT_EQ(reader.size(), pages.size());
    PageBuffer buffer(3 * kPageBytes);
    reader.read_at(buffer.data(), buffer.size(), 5 * kPageBytes);
    EXPECT_EQ(
        std::memcmp(buffer.data(), pages.data() + (5 * kPageBytes), buffer.size()), 0
    );
    EXPECT_THROW(
        reader.read_at(buffer.data(), kPageBytes, pages.size()), std::runtime_error
    );
    EXPECT_THROW(
        reader.read_at(buffer.data(), 2 * kPageBytes, pages.size() - kPageBytes),
        std::runtime_error
    );
}

// Collect completion tags with a 30-second timeout.
std::vector<uint32_t> collect_reads(AioContext& context, size_t max_per_poll) {
    std::vector<uint32_t> tags;
    std::vector<uint32_t> batch(max_per_poll);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    while (context.in_flight() > 0 && std::chrono::steady_clock::now() < deadline) {
        const size_t count = context.poll(batch.data(), batch.size());
        EXPECT_LE(count, max_per_poll);
        tags.insert(tags.end(), batch.begin(), batch.begin() + static_cast<long>(count));
    }
    return tags;
}

TEST(IvfSsdSearchTest, ContextIsRecreatedAfterAnError) {
    RABITQ_SKIP_WITHOUT_DIRECT_IO();
    const rabitq_test::TempFile path("ivf_ssd_search_aio.ssd");
    constexpr size_t kPages = 300;
    const PageBuffer pages = make_pages(kPages);
    write_file(path.path(), pages);
    const DirectFile file(path.path());

    AioContext context;
    EXPECT_FALSE(context.is_open());
    PageBuffer buffers(kMaxReadsInFlight * kPageBytes);
    std::vector<ReadRequest> requests(kMaxReadsInFlight);
    for (size_t i = 0; i < kMaxReadsInFlight; ++i) {
        requests[i].buffer = buffers.data() + (i * kPageBytes);
        requests[i].size = kPageBytes;
        requests[i].offset = (kPages - 1 - i) * kPageBytes;
        requests[i].tag = static_cast<uint32_t>(i);
    }
    context.open(kMaxReadsInFlight);
    EXPECT_TRUE(context.is_open());
    context.submit(file.fd(), requests.data(), kMaxReadsInFlight);
    EXPECT_EQ(context.in_flight(), kMaxReadsInFlight);
    std::vector<uint32_t> tags = collect_reads(context, 7);
    EXPECT_EQ(context.in_flight(), 0U);
    std::sort(tags.begin(), tags.end());
    std::vector<uint32_t> expected_tags(kMaxReadsInFlight);
    std::iota(expected_tags.begin(), expected_tags.end(), 0U);
    EXPECT_EQ(tags, expected_tags);
    for (size_t i = 0; i < kMaxReadsInFlight; ++i) {
        EXPECT_EQ(
            std::memcmp(
                buffers.data() + (i * kPageBytes),
                pages.data() + requests[i].offset,
                kPageBytes
            ),
            0
        ) << "read "
          << i;
    }

    // A read at the end of the file returns no bytes, which poll reports.
    requests[0].offset = file.size();
    context.submit(file.fd(), requests.data(), 1);
    std::string message;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    while (message.empty() && std::chrono::steady_clock::now() < deadline) {
        try {
            uint32_t tag = 0;
            static_cast<void>(context.poll(&tag, 1));
        } catch (const std::runtime_error& error) { message = error.what(); }
    }
    EXPECT_EQ(
        message,
        "IVF-SSD short read at offset " + std::to_string(file.size()) + ": 0 of 4096 bytes"
    );

    context.reset();
    EXPECT_FALSE(context.is_open());
    EXPECT_EQ(context.in_flight(), 0U);
    context.open(1);
    requests[0].offset = 3 * kPageBytes;
    context.submit(file.fd(), requests.data(), 1);
    EXPECT_EQ(collect_reads(context, 1), (std::vector<uint32_t>{0}));
    EXPECT_EQ(std::memcmp(buffers.data(), pages.data() + (3 * kPageBytes), kPageBytes), 0);
}

// Search over a stored index built in the test

// Place the queries near well-separated anchors so the same group wins under
// both L2 and inner product.
struct Dataset {
    size_t dim = 0;
    size_t num_points = 0;
    size_t num_queries = 0;
    std::vector<float> points;   // num_points x dim
    std::vector<uint8_t> bytes;  // the same values, for uint8 data
    std::vector<PID> clusters;   // cluster of each point
    std::vector<float> queries;  // num_queries x dim
};

Dataset make_dataset(
    size_t dim,
    size_t num_anchors,
    size_t copies,
    size_t num_filled_clusters,
    size_t num_queries,
    bool uint8_values,
    uint32_t seed
) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> high(0.7F, 1.0F);
    std::uniform_real_distribution<float> low(0.0F, 0.06F);
    std::uniform_int_distribution<int> nudge(-2, 2);
    std::normal_distribution<float> noise(0.0F, 1.0F);
    Dataset data;
    data.dim = dim;
    data.num_points = num_anchors * copies;
    data.num_queries = num_queries;
    std::vector<size_t> coordinates(dim);
    std::iota(coordinates.begin(), coordinates.end(), size_t{0});
    std::vector<float> anchors(num_anchors * dim);
    for (size_t a = 0; a < num_anchors; ++a) {
        std::shuffle(coordinates.begin(), coordinates.end(), rng);
        float* anchor = anchors.data() + (a * dim);
        for (size_t j = 0; j < dim; ++j) {
            anchor[coordinates[j]] = j < dim / 3 ? high(rng) : low(rng);
        }
        if (uint8_values) {
            for (size_t d = 0; d < dim; ++d) {
                anchor[d] = std::round(anchor[d] * 255.0F);
            }
        }
        for (size_t copy = 0; copy < copies; ++copy) {
            for (size_t d = 0; d < dim; ++d) {
                float value = 0;
                if (uint8_values) {
                    value = std::clamp(
                        anchor[d] + static_cast<float>(nudge(rng)), 0.0F, 255.0F
                    );
                    data.bytes.push_back(static_cast<uint8_t>(value));
                } else {
                    value = anchor[d] + (0.01F * noise(rng));
                }
                data.points.push_back(value);
            }
            data.clusters.push_back(static_cast<PID>(a % num_filled_clusters));
        }
    }
    const float query_noise = uint8_values ? 0.5F : 0.002F;
    for (size_t q = 0; q < num_queries; ++q) {
        const size_t a = (q * num_anchors) / num_queries;
        for (size_t d = 0; d < dim; ++d) {
            data.queries.push_back(anchors[(a * dim) + d] + (query_noise * noise(rng)));
        }
    }
    return data;
}

// A router that ranks clusters exactly, with the distances of the routing it imitates:
// ||q' - c'|| under L2; 1 - <q', u> for Flat and HNSW and ||q' / |q'| - u|| for IRQ under
// inner product, with u the unit direction of c'.
class TestRouter final : public Router {
   public:
    TestRouter(
        MetricType metric,
        Routing routing,
        const FloatStorage& rotated_centers,
        size_t num_clusters,
        size_t padded_dim
    )
        : metric_(metric)
        , routing_(routing)
        , num_clusters_(num_clusters)
        , padded_dim_(padded_dim)
        , vectors_(rotated_centers) {
        if (metric == METRIC_IP) {
            for (size_t cluster = 0; cluster < num_clusters; ++cluster) {
                normalize(vectors_.data() + (cluster * padded_dim));
            }
        }
    }

    [[nodiscard]] Routing routing() const override { return routing_; }
    [[nodiscard]] size_t num_inner_clusters() const override { return 0; }
    [[nodiscard]] std::unique_ptr<RoutingScratch> make_scratch() const override {
        return std::make_unique<RoutingScratch>();
    }

    void route(
        const float* rotated_query,
        size_t nprobe,
        size_t /*inner_nprobe*/,
        RoutingScratch& /*scratch*/,
        std::vector<Probe>& probes
    ) const override {
        if (failures_.fetch_sub(1) > 0) {
            throw std::runtime_error("test routing failure");
        }
        std::vector<float> query(rotated_query, rotated_query + padded_dim_);
        if (metric_ == METRIC_IP && routing_ == Routing::IRQ) {
            normalize(query.data());
        }
        std::vector<Probe> all;
        for (size_t cluster = 0; cluster < num_clusters_; ++cluster) {
            const float* vector = vectors_.data() + (cluster * padded_dim_);
            float distance = 0;
            if (metric_ == METRIC_IP && routing_ != Routing::IRQ) {
                distance = 1.0F - dot_product<float>(query.data(), vector, padded_dim_);
            } else {
                distance =
                    std::sqrt(euclidean_sqr<float>(query.data(), vector, padded_dim_));
            }
            all.emplace_back(static_cast<PID>(cluster), distance);
        }
        std::sort(all.begin(), all.end(), [](const Probe& first, const Probe& second) {
            return first.distance < second.distance ||
                   (first.distance == second.distance && first.id < second.id);
        });
        probes.assign(all.begin(), all.begin() + static_cast<long>(nprobe));
    }

    void assign(
        const float* /*rotated_points*/,
        size_t /*num_points*/,
        size_t /*num_threads*/,
        PID* /*cluster_ids*/
    ) const override {
        throw std::logic_error("unused");
    }

    [[nodiscard]] uint64_t memory_bytes() const override { return 0; }

    [[nodiscard]] std::vector<index_detail::format2::SectionWrite>
    sections() const override {
        return {};
    }

    // The next `count` routes throw std::runtime_error.
    void fail_next(int count) const { failures_ = count; }

   private:
    void normalize(float* vector) const {
        double sum = 0;
        for (size_t i = 0; i < padded_dim_; ++i) {
            sum += static_cast<double>(vector[i]) * vector[i];
        }
        const double norm = std::sqrt(sum);
        if (norm > 0) {
            for (size_t i = 0; i < padded_dim_; ++i) {
                vector[i] = static_cast<float>(vector[i] / norm);
            }
        }
    }

    MetricType metric_;
    Routing routing_;
    size_t num_clusters_;
    size_t padded_dim_;
    FloatStorage vectors_;
    mutable std::atomic<int> failures_{0};
};

struct IndexSpec {
    MetricType metric = METRIC_L2;
    Routing routing = Routing::Flat;
    size_t nbits = 32;
    std::optional<RawType> raw_type = RawType::Float32;
    size_t mem_dim = 0;  // 0 keeps every dimension in memory
    size_t num_clusters = 9;
};

// With drain_alpha = 1, pruning preserves the top k among the reranked points in the
// probed clusters if their lower bounds do not exceed the k-th distance and no tie
// crosses rank k.
struct Expected {
    std::vector<uint64_t> ids;
    std::vector<float> distances;
    std::vector<float> by_point;  // distance of every probed point; NaN elsewhere
    bool lower_bounds_hold = true;
    std::string failure;
};

// Build the stored layout directly so the tests can control routing and file I/O.
class TestIndex {
   public:
    TestIndex(const Dataset& data, const IndexSpec& spec, const std::string& name)
        : file_name_(name + ".bin"), temp_(file_name_), spec_(spec) {
        dim_ = data.dim;
        padded_dim_ = (dim_ + 63) / 64 * 64;
        num_points_ = data.num_points;
        const size_t num_clusters = spec.num_clusters;
        rotator_.reset(
            choose_rotator<float>(dim_, RotatorType::FhtBlockRotator, padded_dim_, 7)
        );
        layout_ = make_layout(
            dim_,
            padded_dim_,
            spec.nbits,
            spec.mem_dim == 0 ? padded_dim_ : spec.mem_dim,
            spec.raw_type
        );

        // Encoding centers: each cluster's mean; an empty cluster gets one of its own.
        centers_.assign(num_clusters * dim_, 0.0F);
        std::vector<double> sums(num_clusters * dim_, 0.0);
        std::vector<size_t> counts(num_clusters, 0);
        std::vector<double> total(dim_, 0.0);
        for (size_t i = 0; i < num_points_; ++i) {
            const PID cluster = data.clusters[i];
            ++counts[cluster];
            for (size_t d = 0; d < dim_; ++d) {
                sums[(cluster * dim_) + d] += data.points[(i * dim_) + d];
                total[d] += data.points[(i * dim_) + d];
            }
        }
        for (size_t cluster = 0; cluster < num_clusters; ++cluster) {
            const auto count = static_cast<double>(counts[cluster]);
            const double scale = 1.1 + (0.1 * static_cast<double>(cluster));
            for (size_t d = 0; d < dim_; ++d) {
                centers_[(cluster * dim_) + d] = static_cast<float>(
                    count != 0 ? sums[(cluster * dim_) + d] / count
                               : total[d] / static_cast<double>(num_points_) * scale
                );
            }
        }
        rotated_centers_.assign(num_clusters * padded_dim_, 0.0F);
        for (size_t cluster = 0; cluster < num_clusters; ++cluster) {
            rotator_->rotate(
                centers_.data() + (cluster * dim_),
                rotated_centers_.data() + (cluster * padded_dim_)
            );
        }
        if (spec.metric == METRIC_IP) {
            for (size_t cluster = 0; cluster < num_clusters; ++cluster) {
                const float sqr_norm = l2norm_sqr<float>(
                    rotated_centers_.data() + (cluster * padded_dim_), padded_dim_
                );
                center_sqr_norms_.push_back(sqr_norm);
                center_norms_.push_back(std::sqrt(sqr_norm));
            }
        }

        // Kept records, as add writes them.
        const KeptRecord kept(layout_);
        PointEncoder encoder(layout_, spec.metric, quant::RabitqConfig{});
        std::vector<std::vector<char>> records(
            num_points_, std::vector<char>(kept.bytes())
        );
        std::vector<float> rotated(padded_dim_);
        for (size_t i = 0; i < num_points_; ++i) {
            const PID cluster = data.clusters[i];
            rotator_->rotate(data.points.data() + (i * dim_), rotated.data());
            const float* center = centers_.data() + (cluster * dim_);
            const float* rotated_center = rotated_centers_.data() + (cluster * padded_dim_);
            if (layout_.raw() && *layout_.raw_type == RawType::Uint8) {
                encoder.encode(
                    data.bytes.data() + (i * dim_),
                    rotated.data(),
                    center,
                    rotated_center,
                    cluster,
                    i,
                    records[i].data()
                );
            } else {
                encoder.encode(
                    data.points.data() + (i * dim_),
                    rotated.data(),
                    center,
                    rotated_center,
                    cluster,
                    i,
                    records[i].data()
                );
            }
        }

        // Members in stored order.
        members_.resize(num_clusters);
        for (size_t i = 0; i < num_points_; ++i) {
            members_[data.clusters[i]].push_back(i);
        }
        std::vector<uint64_t> sizes(num_clusters);
        for (size_t cluster = 0; cluster < num_clusters; ++cluster) {
            std::stable_sort(
                members_[cluster].begin(),
                members_[cluster].end(),
                [&](size_t first, size_t second) {
                    return member_precedes(
                        KeptRecord::order_key(records[first].data()),
                        first,
                        KeptRecord::order_key(records[second].data()),
                        second
                    );
                }
            );
            sizes[cluster] = members_[cluster].size();
        }
        clusters_ = make_cluster_table(layout_, sizes.data(), num_clusters);

        // FastScan blocks, IDs and companion records.
        codes_.assign(clusters_.code_bytes, 0);
        ids_ = IdArray(32, num_points_);
        companion_.assign(companion_bytes(clusters_), 0);
        std::vector<uint8_t> prefix(kept.prefix_bytes() * fastscan::kBatchSize);
        for (size_t cluster = 0; cluster < num_clusters; ++cluster) {
            const std::vector<size_t>& members = members_[cluster];
            for (uint64_t block = 0; block < num_blocks(members.size()); ++block) {
                const size_t first = block * fastscan::kBatchSize;
                const size_t count = std::min(fastscan::kBatchSize, members.size() - first);
                BatchDataMap<float> batch(
                    codes_.data() + clusters_.code_offsets[cluster] +
                        (block * layout_.batch_bytes),
                    layout_.mem_dim
                );
                std::fill(prefix.begin(), prefix.end(), 0);
                for (size_t lane = 0; lane < count; ++lane) {
                    const char* record = records[members[first + lane]].data();
                    std::memcpy(
                        prefix.data() + (lane * kept.prefix_bytes()),
                        KeptRecord::prefix_code(record),
                        kept.prefix_bytes()
                    );
                    const PrefixFactors factors = kept.factors(record);
                    batch.f_add()[lane] = factors.add;
                    batch.f_rescale()[lane] = factors.rescale;
                    batch.f_error()[lane] = factors.error;
                }
                fastscan::pack_codes(
                    layout_.mem_dim, prefix.data(), count, batch.bin_code()
                );
            }
            for (size_t r = 0; r < members.size(); ++r) {
                ids_.set(clusters_.id_offsets[cluster] + r, members[r]);
                std::memcpy(
                    companion_.data() + record_offset(layout_, clusters_, cluster, r),
                    kept.payload(records[members[r]].data()),
                    kept.payload_bytes()
                );
            }
        }
        write_file(companion_path(), companion_);
        file_ = std::make_unique<DirectFile>(companion_path());
        router_ = std::make_unique<TestRouter>(
            spec.metric, spec.routing, rotated_centers_, num_clusters, padded_dim_
        );
    }

    [[nodiscard]] StoredIndex stored() const {
        StoredIndex index;
        index.layout = &layout_;
        index.clusters = &clusters_;
        index.codes = codes_.data();
        index.ids = &ids_;
        index.metric = spec_.metric;
        index.rotator = rotator_.get();
        index.router = router_.get();
        index.file = file_.get();
        if (spec_.metric == METRIC_IP) {
            index.center_norms = center_norms_.data();
            index.center_sqr_norms = center_sqr_norms_.data();
        }
        return index;
    }

    // Use the codec to compute reference distances for all probed points.
    [[nodiscard]] Expected expected(
        const float* query, size_t k, size_t nprobe, bool high_accuracy
    ) const {
        FloatStorage rotated(padded_dim_);
        rotator_->rotate(query, rotated.data());
        const std::unique_ptr<RoutingScratch> scratch = router_->make_scratch();
        std::vector<Probe> probes;
        router_->route(rotated.data(), nprobe, (nprobe + 1) / 2, *scratch, probes);
        const bool inner_product = spec_.metric == METRIC_IP;
        const float norm = inner_product ? query_norm(rotated.data(), padded_dim_) : 0.0F;
        PrefixQuery prefix_query;
        prefix_query.reset(rotated.data(), layout_, spec_.metric, high_accuracy);
        RawQuery raw_query;
        if (layout_.raw()) {
            raw_query.reset(query, layout_, spec_.metric);
        }

        struct Scored {
            uint64_t id;
            float distance;
            float lower_bound;
        };
        std::vector<Scored> scored;
        Expected expected;
        expected.by_point.assign(num_points_, std::numeric_limits<float>::quiet_NaN());
        std::array<float, fastscan::kBatchSize> estimates{};
        std::array<float, fastscan::kBatchSize> lower_bounds{};
        std::array<float, fastscan::kBatchSize> ips{};
        for (const Probe& probe : probes) {
            const size_t cluster = probe.id;
            const ProbeTerms terms = probe_terms(
                spec_.metric,
                spec_.routing,
                probe.distance,
                norm,
                inner_product ? center_norms_[cluster] : 0.0F,
                inner_product ? center_sqr_norms_[cluster] : 0.0F
            );
            prefix_query.set_probe(terms);
            const std::vector<size_t>& members = members_[cluster];
            for (uint64_t block = 0; block < num_blocks(members.size()); ++block) {
                prefix_query.estimate(
                    codes_.data() + clusters_.code_offsets[cluster] +
                        (block * layout_.batch_bytes),
                    estimates.data(),
                    lower_bounds.data(),
                    ips.data()
                );
                const size_t first = block * fastscan::kBatchSize;
                const size_t count = std::min(fastscan::kBatchSize, members.size() - first);
                for (size_t lane = 0; lane < count; ++lane) {
                    const size_t r = first + lane;
                    const char* record =
                        companion_.data() + record_offset(layout_, clusters_, cluster, r);
                    const float distance =
                        layout_.raw() ? raw_query.distance(record)
                                      : prefix_query.refine(record, terms, ips[lane]);
                    scored.push_back(
                        {ids_.get(clusters_.id_offsets[cluster] + r),
                         distance,
                         lower_bounds[lane]}
                    );
                    expected.by_point[members[r]] = distance;
                }
            }
        }
        std::sort(scored.begin(), scored.end(), [](const Scored& a, const Scored& b) {
            return a.distance < b.distance || (a.distance == b.distance && a.id < b.id);
        });
        const size_t capacity = std::min<size_t>(k, num_points_);
        const size_t count = std::min(capacity, scored.size());
        if (scored.size() >= capacity) {
            const float kth = scored[capacity - 1].distance;
            for (size_t i = 0; i < capacity; ++i) {
                if (scored[i].lower_bound > kth) {
                    expected.lower_bounds_hold = false;
                    expected.failure = "the lower bound of result " + std::to_string(i) +
                                       " is above the k-th distance";
                }
            }
            if (scored.size() > capacity && scored[capacity].distance == kth) {
                expected.lower_bounds_hold = false;
                expected.failure = "the k-th distance is tied";
            }
        }
        for (size_t i = 0; i < count; ++i) {
            expected.ids.push_back(scored[i].id);
            expected.distances.push_back(scored[i].distance);
        }
        return expected;
    }

    // Expected results of every query of `data`, each with its lower bounds checked.
    [[nodiscard]] std::vector<Expected> expected_all(
        const Dataset& data, size_t k, size_t nprobe, bool high_accuracy
    ) const {
        std::vector<Expected> all;
        for (size_t q = 0; q < data.num_queries; ++q) {
            all.push_back(
                expected(data.queries.data() + (q * dim_), k, nprobe, high_accuracy)
            );
        }
        return all;
    }

    // Set the format's mark of a removed point, an infinite additive factor.
    void mark_removed(size_t point) {
        for (size_t cluster = 0; cluster < members_.size(); ++cluster) {
            const std::vector<size_t>& members = members_[cluster];
            const auto position = std::find(members.begin(), members.end(), point);
            if (position == members.end()) {
                continue;
            }
            const auto row = static_cast<size_t>(position - members.begin());
            BatchDataMap<float> batch(
                codes_.data() + clusters_.code_offsets[cluster] +
                    (row / fastscan::kBatchSize * layout_.batch_bytes),
                layout_.mem_dim
            );
            batch.f_add()[row % fastscan::kBatchSize] = kInfinity;
        }
    }

    void restore_companion() {
        file_.reset();
        write_file(companion_path(), companion_);
        file_ = std::make_unique<DirectFile>(companion_path());
    }

    [[nodiscard]] std::string companion_path() const { return temp_.path() + ".ssd"; }
    [[nodiscard]] const Layout& layout() const { return layout_; }
    [[nodiscard]] const ClusterTable& clusters() const { return clusters_; }
    [[nodiscard]] const TestRouter& router() const { return *router_; }
    [[nodiscard]] size_t num_clusters() const { return spec_.num_clusters; }
    [[nodiscard]] size_t num_points() const { return num_points_; }
    [[nodiscard]] WorkerPool& pool() { return pool_; }

    [[nodiscard]] std::vector<Probe> probes(const float* query, size_t nprobe) const {
        FloatStorage rotated(padded_dim_);
        rotator_->rotate(query, rotated.data());
        const std::unique_ptr<RoutingScratch> scratch = router_->make_scratch();
        std::vector<Probe> result;
        router_->route(rotated.data(), nprobe, (nprobe + 1) / 2, *scratch, result);
        return result;
    }

   private:
    std::string file_name_;
    rabitq_test::TempFile temp_;
    IndexSpec spec_;
    size_t dim_ = 0;
    size_t padded_dim_ = 0;
    size_t num_points_ = 0;
    std::unique_ptr<Rotator<float>> rotator_;
    Layout layout_;
    FloatStorage centers_;
    FloatStorage rotated_centers_;
    std::vector<float> center_norms_;
    std::vector<float> center_sqr_norms_;
    std::vector<std::vector<size_t>> members_;  // points of each cluster in stored order
    ClusterTable clusters_;
    ByteStorage codes_;
    IdArray ids_;
    PageBuffer companion_;
    std::unique_ptr<TestRouter> router_;
    std::unique_ptr<DirectFile> file_;
    // Destroyed before the file, as in the engine.
    WorkerPool pool_;
};

struct SearchOutput {
    std::vector<Id> ids;
    std::vector<float> distances;
    std::vector<IvfSsdSearchStats> stats;
};

SearchOutput run_search(
    TestIndex& index,
    const Dataset& data,
    size_t k,
    const IvfSsdSearchOptions& options,
    bool with_stats = false
) {
    SearchOutput output;
    output.ids.assign(data.num_queries * k, 0);
    output.distances.assign(data.num_queries * k, 0.0F);
    if (with_stats) {
        output.stats.resize(data.num_queries);
    }
    search(
        index.stored(),
        index.pool(),
        data.queries.data(),
        data.num_queries,
        k,
        output.ids.data(),
        output.distances.data(),
        options,
        with_stats ? output.stats.data() : nullptr
    );
    return output;
}

// I/O order may permute tied results. Compare IDs within each distance group.
void expect_results(
    const Expected& expected, const Id* ids, const float* distances, size_t k
) {
    const size_t count = expected.ids.size();
    for (size_t i = 0; i < k; ++i) {
        if (i >= count) {
            EXPECT_EQ(ids[i], kNoId) << "slot " << i;
            if (distances != nullptr) {
                EXPECT_EQ(distances[i], kInfinity) << "slot " << i;
            }
        } else if (distances != nullptr) {
            EXPECT_EQ(distances[i], expected.distances[i]) << "rank " << i;
        }
    }
    size_t begin = 0;
    while (begin < count) {
        size_t end = begin + 1;
        while (end < count && expected.distances[end] == expected.distances[begin]) {
            ++end;
        }
        std::vector<uint64_t> wanted(
            expected.ids.begin() + static_cast<long>(begin),
            expected.ids.begin() + static_cast<long>(end)
        );
        std::vector<uint64_t> found;
        for (size_t i = begin; i < end; ++i) {
            found.push_back(static_cast<uint64_t>(ids[i]));
        }
        std::sort(wanted.begin(), wanted.end());
        std::sort(found.begin(), found.end());
        EXPECT_EQ(found, wanted) << "ranks " << begin << " to " << end - 1;
        begin = end;
    }
}

void expect_all_results(
    const std::vector<Expected>& expected, const SearchOutput& output, size_t k
) {
    for (size_t q = 0; q < expected.size(); ++q) {
        SCOPED_TRACE("query " + std::to_string(q));
        expect_results(
            expected[q], output.ids.data() + (q * k), output.distances.data() + (q * k), k
        );
    }
}

void assert_lower_bounds_hold(const std::vector<Expected>& expected) {
    for (size_t q = 0; q < expected.size(); ++q) {
        ASSERT_TRUE(expected[q].lower_bounds_hold)
            << "query " << q << ": " << expected[q].failure;
    }
}

IvfSsdSearchOptions exhaustive(const TestIndex& index, size_t queue_depth = 16) {
    IvfSsdSearchOptions options;
    options.nprobe = index.num_clusters();
    options.queue_depth = queue_depth;
    options.drain_alpha = 1.0F;
    options.num_threads = 1;
    return options;
}

size_t leased_workers(
    const TestIndex& index, const Dataset& data, const IvfSsdSearchOptions& options
) {
    return resolve_query_settings(options, kTopK, data.num_queries, index.num_clusters())
        .num_workers;
}

std::string index_name(const std::string& base, const IndexSpec& spec) {
    return "ivf_ssd_search_" + base + "_" + metric_name(spec.metric) + "_" +
           routing_name(spec.routing) + "_" + std::to_string(spec.nbits) + "_" +
           std::to_string(spec.mem_dim);
}

TEST(IvfSsdSearchTest, RawFloatResultsAreExactAtFullProbe) {
    RABITQ_SKIP_WITHOUT_DIRECT_IO();
    const Dataset data = make_dataset(120, 48, 12, 8, 12, false, 11);
    for (const MetricType metric : {METRIC_L2, METRIC_IP}) {
        for (const Routing routing : {Routing::Flat, Routing::HNSW, Routing::IRQ}) {
            IndexSpec spec;
            spec.metric = metric;
            spec.routing = routing;
            SCOPED_TRACE(std::string(metric_name(metric)) + " " + routing_name(routing));
            TestIndex index(data, spec, index_name("raw_exact", spec));
            for (const bool high_accuracy : {true, false}) {
                SCOPED_TRACE(high_accuracy ? "high accuracy" : "standard");
                const std::vector<Expected> expected =
                    index.expected_all(data, kTopK, index.num_clusters(), high_accuracy);
                assert_lower_bounds_hold(expected);
                for (const size_t queue_depth : {size_t{1}, size_t{8}, size_t{200}}) {
                    SCOPED_TRACE("queue depth " + std::to_string(queue_depth));
                    IvfSsdSearchOptions options = exhaustive(index, queue_depth);
                    options.high_accuracy = high_accuracy;
                    expect_all_results(
                        expected, run_search(index, data, kTopK, options), kTopK
                    );
                }
            }
        }
    }
}

TEST(IvfSsdSearchTest, ExtraBitDistancesFollowTheCodec) {
    RABITQ_SKIP_WITHOUT_DIRECT_IO();
    // 200 dimensions padded to 256: half of them in memory or all of them.
    const Dataset data = make_dataset(200, 48, 12, 8, 12, false, 13);
    for (const MetricType metric : {METRIC_L2, METRIC_IP}) {
        for (const size_t nbits : {size_t{2}, size_t{5}, size_t{9}}) {
            for (const size_t mem_dim : {size_t{128}, size_t{256}}) {
                IndexSpec spec;
                spec.metric = metric;
                spec.nbits = nbits;
                spec.raw_type = std::nullopt;
                spec.mem_dim = mem_dim;
                spec.routing = metric == METRIC_IP ? Routing::IRQ : Routing::Flat;
                SCOPED_TRACE(
                    std::string(metric_name(metric)) + " nbits " + std::to_string(nbits) +
                    " mem_dim " + std::to_string(mem_dim)
                );
                TestIndex index(data, spec, index_name("ex_bits", spec));
                const std::vector<Expected> expected =
                    index.expected_all(data, kTopK, index.num_clusters(), true);
                assert_lower_bounds_hold(expected);
                expect_all_results(
                    expected, run_search(index, data, kTopK, exhaustive(index)), kTopK
                );
            }
        }
    }
}

TEST(IvfSsdSearchTest, RawUint8ResultsAreExact) {
    RABITQ_SKIP_WITHOUT_DIRECT_IO();
    // 100 dimensions padded to 128: the records and the query carry zero padding.
    const Dataset data = make_dataset(100, 40, 12, 6, 10, true, 17);
    for (const MetricType metric : {METRIC_L2, METRIC_IP}) {
        for (const Routing routing : {Routing::Flat, Routing::IRQ}) {
            IndexSpec spec;
            spec.metric = metric;
            spec.routing = routing;
            spec.raw_type = RawType::Uint8;
            spec.num_clusters = 7;
            SCOPED_TRACE(std::string(metric_name(metric)) + " " + routing_name(routing));
            TestIndex index(data, spec, index_name("raw_uint8", spec));
            ASSERT_EQ(index.layout().record_bytes, 128U);
            const std::vector<Expected> expected =
                index.expected_all(data, kTopK, index.num_clusters(), true);
            assert_lower_bounds_hold(expected);
            const SearchOutput output =
                run_search(index, data, kTopK, exhaustive(index, 4));
            expect_all_results(expected, output, kTopK);
            // The distances are exact, from the values as added.
            for (size_t q = 0; q < data.num_queries; ++q) {
                const float* query = data.queries.data() + (q * data.dim);
                for (size_t i = 0; i < kTopK; ++i) {
                    const auto point = static_cast<size_t>(output.ids[(q * kTopK) + i]);
                    double exact = 0;
                    for (size_t d = 0; d < data.dim; ++d) {
                        const double value = data.bytes[(point * data.dim) + d];
                        exact += metric == METRIC_L2
                                     ? (query[d] - value) * (query[d] - value)
                                     : -static_cast<double>(query[d]) * value;
                    }
                    if (metric == METRIC_IP) {
                        exact += 1;
                    }
                    EXPECT_NEAR(
                        output.distances[(q * kTopK) + i],
                        exact,
                        1e-5 * std::fabs(exact) + 1e-3
                    );
                }
            }
        }
    }
}

TEST(IvfSsdSearchTest, TwoPageRecords) {
    RABITQ_SKIP_WITHOUT_DIRECT_IO();
    // 1100 dimensions padded to 1152: 4608-byte records over two pages, one per read.
    const Dataset data = make_dataset(1100, 20, 10, 4, 6, false, 19);
    for (const MetricType metric : {METRIC_L2, METRIC_IP}) {
        IndexSpec spec;
        spec.metric = metric;
        spec.num_clusters = 5;
        SCOPED_TRACE(metric_name(metric));
        TestIndex index(data, spec, index_name("two_pages", spec));
        ASSERT_EQ(index.layout().pages_per_read, 2U);
        ASSERT_EQ(index.layout().records_per_read, 1U);
        const std::vector<Expected> expected =
            index.expected_all(data, 5, index.num_clusters(), true);
        assert_lower_bounds_hold(expected);
        const SearchOutput output = run_search(index, data, 5, exhaustive(index, 8), true);
        expect_all_results(expected, output, 5);
        for (const IvfSsdSearchStats& stats : output.stats) {
            EXPECT_GT(stats.read_requests, 0U);
            EXPECT_EQ(stats.read_pages, 2 * stats.read_requests);
        }
    }
}

TEST(IvfSsdSearchTest, EveryPointIsScoredWithItsOwnProbe) {
    RABITQ_SKIP_WITHOUT_DIRECT_IO();
    // Set k above the point count to check every refinement without pruning.
    const Dataset data = make_dataset(200, 24, 6, 8, 6, false, 83);
    const size_t k = data.num_points + 3;
    std::vector<IndexSpec> specs(5);
    specs[0].metric = METRIC_L2;
    specs[0].routing = Routing::Flat;
    specs[0].nbits = 5;
    specs[0].mem_dim = 128;
    specs[1].metric = METRIC_L2;
    specs[1].routing = Routing::IRQ;
    specs[1].nbits = 2;
    specs[2].metric = METRIC_IP;
    specs[2].routing = Routing::Flat;
    specs[2].nbits = 5;
    specs[2].mem_dim = 128;
    specs[3].metric = METRIC_IP;
    specs[3].routing = Routing::HNSW;
    specs[3].nbits = 2;
    specs[4].metric = METRIC_IP;
    specs[4].routing = Routing::IRQ;
    specs[4].nbits = 9;
    for (IndexSpec& spec : specs) {
        spec.raw_type = std::nullopt;
        SCOPED_TRACE(
            std::string(metric_name(spec.metric)) + " " + routing_name(spec.routing) +
            " nbits " + std::to_string(spec.nbits) + " mem_dim " +
            std::to_string(spec.mem_dim)
        );
        TestIndex index(data, spec, index_name("every_point", spec));
        for (const size_t nprobe : {index.num_clusters(), size_t{4}}) {
            SCOPED_TRACE("nprobe " + std::to_string(nprobe));
            const std::vector<Expected> expected =
                index.expected_all(data, k, nprobe, true);
            if (nprobe == index.num_clusters()) {
                ASSERT_EQ(expected[0].ids.size(), data.num_points);
            }
            IvfSsdSearchOptions options = exhaustive(index, 4);
            options.nprobe = nprobe;
            expect_all_results(expected, run_search(index, data, k, options), k);
        }
    }
}

TEST(IvfSsdSearchTest, RemovedPointsAreSkipped) {
    RABITQ_SKIP_WITHOUT_DIRECT_IO();
    const Dataset data = make_dataset(120, 24, 6, 5, 4, false, 47);
    for (const MetricType metric : {METRIC_L2, METRIC_IP}) {
        for (const size_t nbits : {size_t{9}, size_t{32}}) {
            IndexSpec spec;
            spec.metric = metric;
            spec.nbits = nbits;
            if (nbits != 32) {
                spec.raw_type = std::nullopt;
            }
            SCOPED_TRACE(index_name("removed", spec));
            TestIndex index(data, spec, index_name("removed", spec));
            std::vector<Id> kept;
            for (size_t point = 0; point < data.num_points; ++point) {
                if (point % 3 == 0) {
                    index.mark_removed(point);
                } else {
                    kept.push_back(static_cast<Id>(point));
                }
            }
            // With room for every point, only the mark can exclude one.
            const size_t k = data.num_points;
            const SearchOutput output = run_search(index, data, k, exhaustive(index));
            for (size_t q = 0; q < data.num_queries; ++q) {
                const auto begin = output.ids.begin() + static_cast<long>(q * k);
                std::vector<Id> found(begin, begin + static_cast<long>(kept.size()));
                std::sort(found.begin(), found.end());
                EXPECT_EQ(found, kept) << "query " << q;
                EXPECT_EQ(*(begin + static_cast<long>(kept.size())), kNoId);
            }
        }
    }
}

TEST(IvfSsdSearchTest, DrainAlphaZeroKeepsTheNearestNeighbour) {
    RABITQ_SKIP_WITHOUT_DIRECT_IO();
    const Dataset data = make_dataset(120, 48, 12, 8, 12, false, 31);
    for (const MetricType metric : {METRIC_L2, METRIC_IP}) {
        IndexSpec spec;
        spec.metric = metric;
        SCOPED_TRACE(metric_name(metric));
        TestIndex index(data, spec, index_name("drain_alpha", spec));
        const std::vector<Expected> expected =
            index.expected_all(data, kTopK, index.num_clusters(), true);
        assert_lower_bounds_hold(expected);
        for (const float alpha : {0.0F, 0.4F}) {
            SCOPED_TRACE("drain_alpha " + std::to_string(alpha));
            IvfSsdSearchOptions options = exhaustive(index, 4);
            options.drain_alpha = alpha;
            const SearchOutput output = run_search(index, data, kTopK, options);
            for (size_t q = 0; q < data.num_queries; ++q) {
                const Id* ids = output.ids.data() + (q * kTopK);
                const float* distances = output.distances.data() + (q * kTopK);
                EXPECT_EQ(static_cast<uint64_t>(ids[0]), expected[q].ids[0]) << q;
                EXPECT_EQ(distances[0], expected[q].distances[0]) << q;
                // Every result is a probed point with its exact distance, in order.
                for (size_t i = 0; i < kTopK && ids[i] != kNoId; ++i) {
                    EXPECT_EQ(
                        distances[i], expected[q].by_point[static_cast<size_t>(ids[i])]
                    );
                    if (i > 0) {
                        EXPECT_LE(distances[i - 1], distances[i]);
                    }
                }
            }
        }
    }
}

TEST(IvfSsdSearchTest, ConcurrentConstSearchesAgree) {
    RABITQ_SKIP_WITHOUT_DIRECT_IO();
    const Dataset data = make_dataset(120, 48, 12, 8, 12, false, 37);
    IndexSpec spec;
    spec.metric = METRIC_IP;
    spec.routing = Routing::HNSW;
    TestIndex index(data, spec, index_name("concurrent", spec));
    const std::vector<Expected> expected =
        index.expected_all(data, kTopK, index.num_clusters(), true);
    assert_lower_bounds_hold(expected);
    std::vector<SearchOutput> outputs(4);
    std::vector<std::thread> threads;
    for (size_t t = 0; t < outputs.size(); ++t) {
        threads.emplace_back([&, t] {
            IvfSsdSearchOptions options = exhaustive(index, 8);
            options.num_threads = 2;
            for (size_t repeat = 0; repeat < 3; ++repeat) {
                outputs[t] = run_search(index, data, kTopK, options);
            }
        });
    }
    for (std::thread& thread : threads) {
        thread.join();
    }
    for (const SearchOutput& output : outputs) {
        expect_all_results(expected, output, kTopK);
    }
    // Every call took its own workers; the pool keeps them for later calls.
    IvfSsdSearchOptions options = exhaustive(index, 8);
    options.num_threads = 2;
    const size_t per_call = leased_workers(index, data, options);
    EXPECT_GE(index.pool().idle_workers(), per_call);
    EXPECT_LE(index.pool().idle_workers(), outputs.size() * per_call);
}

TEST(IvfSsdSearchTest, StatsStayWithinTheirBounds) {
    RABITQ_SKIP_WITHOUT_DIRECT_IO();
    const Dataset data = make_dataset(120, 48, 12, 8, 24, false, 41);
    IndexSpec spec;
    spec.metric = METRIC_L2;
    spec.nbits = 9;
    spec.raw_type = std::nullopt;
    spec.mem_dim = 64;
    TestIndex index(data, spec, index_name("stats", spec));
    IvfSsdSearchOptions options;
    options.nprobe = 4;
    options.queue_depth = 4;
    options.drain_alpha = 0.4F;
    options.num_threads = 2;
    const SearchOutput output = run_search(index, data, kTopK, options, true);
    const Layout& layout = index.layout();
    uint64_t total_reads = 0;
    for (size_t q = 0; q < data.num_queries; ++q) {
        SCOPED_TRACE("query " + std::to_string(q));
        uint64_t scanned = 0;
        uint64_t units = 0;
        for (const Probe& probe : index.probes(data.queries.data() + (q * data.dim), 4)) {
            const uint64_t size = index.clusters().sizes[probe.id];
            scanned += size;
            units += (size + layout.records_per_read - 1) / layout.records_per_read;
        }
        const IvfSsdSearchStats& stats = output.stats[q];
        EXPECT_EQ(stats.points_scanned, scanned);
        EXPECT_LE(stats.read_requests, units);
        EXPECT_EQ(stats.read_pages, stats.read_requests * layout.pages_per_read);
        EXPECT_LE(stats.points_reranked, stats.points_scanned);
        EXPECT_LE(stats.points_reranked, stats.read_requests * layout.records_per_read);
        EXPECT_GE(stats.routing_us, 0.0);
        EXPECT_GE(stats.drain_us, 0.0);
        EXPECT_GE(stats.total_us, stats.routing_us);
        EXPECT_GE(stats.total_us, stats.drain_us);
        total_reads += stats.read_requests;
    }
    EXPECT_GT(total_reads, 0U);
}

TEST(IvfSsdSearchTest, StatsAreOverwrittenPerQuery) {
    RABITQ_SKIP_WITHOUT_DIRECT_IO();
    const Dataset data = make_dataset(120, 48, 12, 8, 6, false, 43);
    IndexSpec spec;
    TestIndex index(data, spec, index_name("stats_overwritten", spec));
    const IvfSsdSearchOptions options = exhaustive(index, 8);
    std::vector<Id> ids(data.num_queries * kTopK);
    std::vector<float> distances(data.num_queries * kTopK);
    IvfSsdSearchStats junk;
    junk.total_us = -5;
    junk.points_scanned = 123456789;
    junk.read_requests = 987654321;
    junk.points_reranked = 55555;
    std::vector<IvfSsdSearchStats> stats(data.num_queries, junk);
    for (size_t repeat = 0; repeat < 2; ++repeat) {
        search(
            index.stored(),
            index.pool(),
            data.queries.data(),
            data.num_queries,
            kTopK,
            ids.data(),
            distances.data(),
            options,
            stats.data()
        );
        for (const IvfSsdSearchStats& query_stats : stats) {
            EXPECT_EQ(query_stats.points_scanned, index.num_points());
            EXPECT_GT(query_stats.read_requests, 0U);
            EXPECT_LT(query_stats.read_requests, 987654321U);
            EXPECT_EQ(query_stats.read_pages, query_stats.read_requests);
            EXPECT_LE(query_stats.points_reranked, index.num_points());
            EXPECT_GE(query_stats.total_us, 0.0);
        }
    }
    const std::vector<Expected> expected =
        index.expected_all(data, kTopK, index.num_clusters(), true);
    assert_lower_bounds_hold(expected);
    search(
        index.stored(),
        index.pool(),
        data.queries.data(),
        data.num_queries,
        kTopK,
        ids.data(),
        nullptr,
        options,
        nullptr
    );
    for (size_t q = 0; q < data.num_queries; ++q) {
        expect_results(expected[q], ids.data() + (q * kTopK), nullptr, kTopK);
    }
}

TEST(IvfSsdSearchTest, RoutingErrorsPropagateAndDropTheFailedWorker) {
    RABITQ_SKIP_WITHOUT_DIRECT_IO();
    const Dataset data = make_dataset(120, 48, 12, 8, 12, false, 61);
    IndexSpec spec;
    TestIndex index(data, spec, index_name("routing_error", spec));
    IvfSsdSearchOptions options = exhaustive(index);
    options.num_threads = 3;
    const size_t workers = leased_workers(index, data, options);
    index.router().fail_next(1);
    EXPECT_THROW(
        static_cast<void>(run_search(index, data, kTopK, options)), std::runtime_error
    );
    EXPECT_EQ(index.pool().idle_workers(), workers - 1);
    const std::vector<Expected> expected =
        index.expected_all(data, kTopK, index.num_clusters(), true);
    assert_lower_bounds_hold(expected);
    expect_all_results(expected, run_search(index, data, kTopK, options), kTopK);
    EXPECT_EQ(index.pool().idle_workers(), workers);
}

// Deep queues let one worker fail while others still have reads in flight.
TEST(IvfSsdSearchTest, ShortReadWithSeveralWorkersDropsTheFailedOnes) {
    RABITQ_SKIP_WITHOUT_DIRECT_IO();
    const Dataset data = make_dataset(120, 48, 12, 8, 24, false, 101);
    IndexSpec spec;
    TestIndex index(data, spec, index_name("short_read_workers", spec));
    const std::vector<Expected> expected =
        index.expected_all(data, kTopK, index.num_clusters(), true);
    assert_lower_bounds_hold(expected);
    IvfSsdSearchOptions options = exhaustive(index, kMaxReadsInFlight);
    options.num_threads = 4;
    const size_t workers = leased_workers(index, data, options);
    expect_all_results(expected, run_search(index, data, kTopK, options), kTopK);
    for (int round = 0; round < 3; ++round) {
        std::filesystem::resize_file(index.companion_path(), kPageBytes);
        try {
            static_cast<void>(run_search(index, data, kTopK, options));
            FAIL() << "a short read went unnoticed";
        } catch (const std::runtime_error& error) {
            EXPECT_EQ(
                std::string(error.what()).rfind("IVF-SSD short read at offset ", 0), 0U
            ) << error.what();
        }
        EXPECT_LT(index.pool().idle_workers(), workers);
        index.restore_companion();
        expect_all_results(expected, run_search(index, data, kTopK, options), kTopK);
        EXPECT_EQ(index.pool().idle_workers(), workers);
    }
}

TEST(IvfSsdSearchTest, WorkerPoolKeepsWorkersForLaterCalls) {
    RABITQ_SKIP_WITHOUT_DIRECT_IO();
    const Dataset data = make_dataset(64, 12, 4, 3, 8, false, 73);
    IndexSpec spec;
    spec.num_clusters = 4;
    TestIndex index(data, spec, index_name("pool", spec));
    IvfSsdSearchOptions options = exhaustive(index);
    options.num_threads = 3;
    static_cast<void>(run_search(index, data, kTopK, options));
    const size_t three = leased_workers(index, data, options);
    EXPECT_EQ(index.pool().idle_workers(), three);
    options.num_threads = 1;
    static_cast<void>(run_search(index, data, kTopK, options));
    EXPECT_EQ(index.pool().idle_workers(), three);
    options.num_threads = 0;
    static_cast<void>(run_search(index, data, kTopK, options));
    EXPECT_EQ(
        index.pool().idle_workers(), std::max(three, leased_workers(index, data, options))
    );
}

// A forked child inherits the worker pool but must open its own AIO contexts.
TEST(IvfSsdSearchTest, ForkedChildSearchesWithItsOwnContexts) {
    RABITQ_SKIP_WITHOUT_DIRECT_IO();
    const Dataset data = make_dataset(120, 48, 12, 8, 12, false, 79);
    IndexSpec spec;
    TestIndex index(data, spec, index_name("fork", spec));
    const std::vector<Expected> expected =
        index.expected_all(data, kTopK, index.num_clusters(), true);
    assert_lower_bounds_hold(expected);
    IvfSsdSearchOptions options = exhaustive(index);
    options.num_threads = 4;
    expect_all_results(expected, run_search(index, data, kTopK, options), kTopK);
    // Reuse a worker from the parent without starting an OpenMP team in the child.
    options.num_threads = 1;
    const SearchOutput reference = run_search(index, data, kTopK, options);
    expect_all_results(expected, reference, kTopK);
    const pid_t child = ::fork();
    ASSERT_GE(child, 0);
    if (child == 0) {
        int status = 0;
        try {
            for (int repeat = 0; repeat < 2 && status == 0; ++repeat) {
                if (run_search(index, data, kTopK, options).distances !=
                    reference.distances) {
                    status = 2;
                }
            }
        } catch (...) { status = 1; }
        ::_exit(status);
    }
    int status = -1;
    ASSERT_EQ(::waitpid(child, &status, 0), child);
    ASSERT_TRUE(WIFEXITED(status));
    EXPECT_EQ(WEXITSTATUS(status), 0) << "1: the child's search threw; 2: wrong results";
    options.num_threads = 4;
    expect_all_results(expected, run_search(index, data, kTopK, options), kTopK);
}

}  // namespace
}  // namespace rabitqlib::ivf_ssd::detail
