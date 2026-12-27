#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <ostream>
#include <string>
#include <vector>

#include "direct_io.hpp"
#include "format/format2.hpp"
#include "format2_file.hpp"
#include "rabitqlib/core/metric.hpp"
#include "rabitqlib/index/ivf_ssd/types.hpp"
#include "rabitqlib/index/ivf_ssd_index.hpp"
#include "rabitqlib/index/types.hpp"
#include "temp_file.hpp"

namespace rabitqlib::ivf_ssd {
namespace {
namespace format2 = index_detail::format2;

struct FrozenCase {
    const char* name;
    size_t nbits;
    MetricType metric;
    Routing routing;
    size_t mem_dim;
    format2::RawType raw_type;
};

void PrintTo(const FrozenCase& value, std::ostream* output) { *output << value.name; }

class IvfSsdFrozenFilesTest : public ::testing::TestWithParam<FrozenCase> {};

// Clusters of 0, 1, 32 and 97 points, in ID order.
std::vector<Id> cluster_members(size_t cluster) {
    const size_t bounds[] = {0, 0, 1, 33, 130};
    std::vector<Id> members;
    for (size_t id = bounds[cluster]; id < bounds[cluster + 1]; ++id) {
        members.push_back(static_cast<Id>(id));
    }
    return members;
}

// IVF-SSD files as release v0.11.0 wrote them. A loaded index cannot be saved again.
TEST_P(IvfSsdFrozenFilesTest, LoadsAndSearchesWithRecordedResults) {
    RABITQ_SKIP_WITHOUT_DIRECT_IO();
    namespace fs = std::filesystem;
    const FrozenCase& c = GetParam();
    const fs::path directory = fs::path(RABITQ_TEST_FIXTURE_ROOT) / "v0.11.0";
    std::ifstream expected(directory / (std::string(c.name) + ".expected"));
    size_t count = 0, dim = 0, nq = 0, k = 0;
    expected >> count >> dim >> nq >> k;
    ASSERT_EQ(count, 130U);
    ASSERT_EQ(dim, 100U);
    ASSERT_EQ(nq, 3U);
    ASSERT_EQ(k, count);
    std::vector<float> queries(nq * dim);
    for (float& value : queries) {
        expected >> value;
    }
    std::vector<float> sorted(nq * count);  // the recorded distances, nearest first
    std::vector<float> by_id(nq * count);
    for (size_t i = 0; i < sorted.size(); ++i) {
        size_t id = count;
        expected >> id >> sorted[i];
        ASSERT_LT(id, count);
        by_id[((i / count) * count) + id] = sorted[i];
    }
    ASSERT_TRUE(expected.good());

    // The source tree may not support O_DIRECT, which reading the companion needs.
    const rabitq_test::TempFile copy(std::string("frozen-") + c.name);
    const fs::path source = directory / (std::string(c.name) + ".index");
    fs::copy_file(source, copy.path());
    fs::copy_file(source.string() + ".ssd", copy.path() + ".ssd");

    auto contents = rabitq_test::read_format2_file(
        copy.path(), format2::IndexKind::IvfSsd, rabitq_test::kIvfSsdSections
    );
    EXPECT_EQ(contents.writer_version, "0.11.0");
    EXPECT_EQ(contents.header.raw_type, c.raw_type);
    const std::string& rotator = contents.bytes(format2::kRotatorSection);
    ASSERT_GE(rotator.size(), 44U);
    uint32_t rotator_method = 0;
    std::memcpy(&rotator_method, rotator.data() + 40, sizeof(rotator_method));
    EXPECT_EQ(rotator_method, 3U);  // FHT/block

    const IvfSsdIndex index = IvfSsdIndex::load(copy.path().c_str());
    EXPECT_EQ(index.dim(), dim);
    EXPECT_EQ(index.num_clusters(), 4U);
    EXPECT_EQ(index.nbits(), c.nbits);
    EXPECT_EQ(index.metric(), c.metric);
    EXPECT_EQ(index.routing(), c.routing);
    EXPECT_EQ(index.mem_dim(), c.mem_dim);
    EXPECT_EQ(index.num_inner_clusters(), c.routing == Routing::IRQ ? 2U : 0U);
    ASSERT_TRUE(index.seed().has_value());
    EXPECT_EQ(*index.seed(), 42U);
    EXPECT_EQ(index.num_points(), count);
    EXPECT_EQ(index.num_stored_points(), count);

    // The lower limit covers a few steps of the quantized lookup table, up to 3.7e-4 each
    // here, so that a table entry may round the other way.
    const auto tolerance = [](float reference) {
        return 2e-4F * std::max(10.0F, std::abs(reference));
    };
    std::vector<Id> ids(nq * count);
    std::vector<float> distances(nq * count);
    IvfSsdSearchOptions options;

    // Every point is returned, so nothing is pruned and the order of the reads has no
    // effect. Points with nearly equal distances may change places on another CPU.
    options.nprobe = 4;
    index.search(queries.data(), nq, count, ids.data(), distances.data(), options);
    for (size_t q = 0; q < nq; ++q) {
        std::vector<bool> seen(count);
        for (size_t i = q * count; i < (q + 1) * count; ++i) {
            ASSERT_GE(ids[i], 0);
            ASSERT_LT(ids[i], static_cast<Id>(count));
            const auto id = static_cast<size_t>(ids[i]);
            EXPECT_FALSE(seen[id]) << "query " << q << " returned " << id << " twice";
            seen[id] = true;
            const float reference = by_id[(q * count) + id];
            EXPECT_NEAR(distances[i], reference, tolerance(reference))
                << "query " << q << " ID " << id;
            EXPECT_NEAR(distances[i], sorted[i], tolerance(sorted[i]));
        }
    }

    // The stored routing sends query q to cluster q + 1.
    options.nprobe = 1;
    index.search(queries.data(), nq, count, ids.data(), distances.data(), options);
    for (size_t q = 0; q < nq; ++q) {
        std::vector<Id> found;
        for (size_t i = q * count; i < (q + 1) * count && ids[i] != kNoId; ++i) {
            found.push_back(ids[i]);
        }
        std::sort(found.begin(), found.end());
        EXPECT_EQ(found, cluster_members(q + 1)) << "query " << q;
    }

    // A short result list prunes points by the bounds that the in-memory codes give, and
    // must still hold the nearest points. One read at a time leaves the most to prune.
    constexpr size_t kShort = 10;
    options.nprobe = 4;
    options.queue_depth = 1;
    options.drain_alpha = 1.0F;
    index.search(queries.data(), nq, kShort, ids.data(), distances.data(), options);
    for (size_t q = 0; q < nq; ++q) {
        for (size_t i = 0; i < kShort; ++i) {
            const float reference = sorted[(q * count) + i];
            EXPECT_NEAR(distances[(q * kShort) + i], reference, tolerance(reference))
                << "query " << q << " rank " << i;
        }
    }
}

INSTANTIATE_TEST_SUITE_P(
    V0110,
    IvfSsdFrozenFilesTest,
    ::testing::Values(
        FrozenCase{
            "ssd2_flat_ip", 2, METRIC_IP, Routing::Flat, 128, format2::RawType::None},
        FrozenCase{"ssd5_hnsw_ip", 5, METRIC_IP, Routing::HNSW, 64, format2::RawType::None},
        FrozenCase{"ssd9_irq_l2", 9, METRIC_L2, Routing::IRQ, 64, format2::RawType::None},
        FrozenCase{
            "ssd32_hnsw_l2", 32, METRIC_L2, Routing::HNSW, 64, format2::RawType::Float32},
        FrozenCase{
            "ssd32_uint8_irq_ip", 32, METRIC_IP, Routing::IRQ, 64, format2::RawType::Uint8}
    ),
    [](const auto& info) { return std::string(info.param.name); }
);
}  // namespace
}  // namespace rabitqlib::ivf_ssd
