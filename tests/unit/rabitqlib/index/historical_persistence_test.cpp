#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <ios>
#include <iterator>
#include <limits>
#include <optional>
#include <ostream>
#include <random>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "format2_file.hpp"
#include "hnsw/hnsw.hpp"
#include "ivf/ivf.hpp"
#include "ivf/ivf_initializer.hpp"
#include "rabitqlib/core/metric.hpp"
#include "rabitqlib/index/format_error.hpp"
#include "rabitqlib/index/hnsw_index.hpp"
#include "rabitqlib/index/ivf_index.hpp"
#include "rabitqlib/index/symqg_index.hpp"
#include "rabitqlib/index/types.hpp"
#include "symqg/symqg.hpp"
#include "temp_file.hpp"

namespace rabitqlib {
namespace {
std::string read_bytes(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
}

// padded_dim follows the padding rule of the writer that produced the fixture set.
struct HistoricalFixtureCase {
    std::string directory;  // subdirectory under RABITQ_TEST_FIXTURE_ROOT
    std::string name;
    size_t padded_dim;
    size_t count = 33;
    size_t ivf_nprobe = 1;
    ivf::InitializerType initializer = ivf::InitializerType::Flat;
};

void PrintTo(const HistoricalFixtureCase& value, std::ostream* output) {
    *output << value.directory << '/' << value.name;
}

class HistoricalPersistenceTest : public ::testing::TestWithParam<HistoricalFixtureCase> {};

TEST_P(HistoricalPersistenceTest, LoadsSearchesResavesAndPreservesStateAfterFailedLoad) {
    const std::filesystem::path directory =
        std::filesystem::path(RABITQ_TEST_FIXTURE_ROOT) / GetParam().directory;
    const auto name = GetParam().name;
    const auto expected_padded_dim = GetParam().padded_dim;
    const auto path = (directory / (name + ".index")).string();
    std::ifstream expected(directory / (name + ".expected"));
    ASSERT_TRUE(expected.is_open());
    size_t count = 0, dim = 0, nq = 0, k = 0;
    expected >> count >> dim >> nq >> k;
    ASSERT_EQ(count, GetParam().count);
    ASSERT_EQ(dim, 65U);
    ASSERT_EQ(nq, 3U);
    ASSERT_EQ(k, 5U);
    std::vector<float> queries(nq * dim), distances(nq * k), reference_distances(nq * k);
    std::vector<PID> ids(nq * k), reference_ids(nq * k);
    for (auto& value : queries) {
        expected >> value;
    }
    for (size_t i = 0; i < ids.size(); ++i) {
        expected >> reference_ids[i] >> reference_distances[i];
    }
    ASSERT_TRUE(expected.good());
    const auto output =
        std::filesystem::temp_directory_path() /
        rabitq_test::process_unique("historical_" + GetParam().directory + "_" + name);
    const auto compare = [&] {
        EXPECT_EQ(ids, reference_ids);
        for (size_t i = 0; i < ids.size(); ++i) {
            EXPECT_NEAR(
                distances[i],
                reference_distances[i],
                2e-4F * std::max(1.0F, std::abs(reference_distances[i]))
            );
        }
    };
    const auto exercise = [&](auto& index, const auto& search) {
        const size_t removed = name.find("qg") == 0 ? 0 : 1;
        const auto check_counts = [&] {
            // Earlier layouts do not record the seed, and migrating them invents none.
            EXPECT_FALSE(index.seed().has_value());
            EXPECT_EQ(index.num_stored_points(), count);
            EXPECT_EQ(index.num_points(), count - removed);
            EXPECT_GE(index.max_elements(), index.num_stored_points());
        };
        index.load(path.c_str());
        check_counts();
        EXPECT_EQ(index.dimension(), dim);
        const auto metric = name.find("_ip") != std::string::npos ? METRIC_IP : METRIC_L2;
        EXPECT_EQ(index.metric_type(), metric);
        search();
        compare();
        index.save(output.string().c_str());
        // Every index saves format 2.
        EXPECT_EQ(read_bytes(output).substr(0, 8), "RABQINDX");
        index.load(output.string().c_str());
        check_counts();
        search();
        compare();
        // Reading format 2 back and saving again reproduces the file.
        const std::string saved = read_bytes(output);
        index.save(output.string().c_str());
        EXPECT_TRUE(read_bytes(output) == saved);
        std::filesystem::resize_file(output, std::filesystem::file_size(output) - 1);
        EXPECT_THROW(index.load(output.string().c_str()), FormatError);
        check_counts();
        search();
        compare();
        std::filesystem::remove(output);
    };
    if (name.find("ivf") == 0) {
        ivf::IVF index;
        exercise(index, [&] {
            EXPECT_EQ(index.padded_dim(), expected_padded_dim);
            EXPECT_EQ(index.initializer_type(), GetParam().initializer);
            index.search_batch(
                queries.data(), nq, k, GetParam().ivf_nprobe, ids.data(), distances.data()
            );
        });
    } else if (name.find("hnsw") == 0) {
        hnsw::HierarchicalNSW index;
        exercise(index, [&] {
            const auto results = index.search(queries.data(), nq, k, 64, 1);
            for (size_t i = 0; i < nq; ++i) {
                ASSERT_EQ(results[i].size(), k);
                for (size_t j = 0; j < k; ++j) {
                    ids[i * k + j] = results[i][j].second;
                    distances[i * k + j] = results[i][j].first;
                }
            }
        });
    } else {
        symqg::QuantizedGraph<float> index;
        exercise(index, [&] {
            EXPECT_EQ(index.padded_dim(), expected_padded_dim);
            // Earlier layouts do not record the construction settings either.
            EXPECT_FALSE(index.ef_construction().has_value());
            EXPECT_FALSE(index.initialization().has_value());
            index.search_batch_with_ef(
                queries.data(), nq, k, ids.data(), distances.data(), 64, 1
            );
        });
    }
}

INSTANTIATE_TEST_SUITE_P(
    V052,
    HistoricalPersistenceTest,
    ::testing::Values(
        HistoricalFixtureCase{"v0.5.2", "ivf4_l2", 128},
        HistoricalFixtureCase{"v0.5.2", "ivf4_ip", 128},
        HistoricalFixtureCase{"v0.5.2", "ivf32_l2", 128},
        HistoricalFixtureCase{"v0.5.2", "ivf32_ip", 128},
        HistoricalFixtureCase{"v0.5.2", "hnsw4_l2", 128},
        HistoricalFixtureCase{"v0.5.2", "hnsw4_ip", 128},
        HistoricalFixtureCase{"v0.5.2", "qg0_l2", 128},
        HistoricalFixtureCase{"v0.5.2", "qg0_ip", 128},
        HistoricalFixtureCase{"v0.5.2", "qg4_l2", 128},
        HistoricalFixtureCase{"v0.5.2", "qg4_ip", 128},
        HistoricalFixtureCase{"v0.5.2", "qg8_l2", 128},
        HistoricalFixtureCase{"v0.5.2", "qg8_ip", 128}
    ),
    [](const auto& info) { return info.param.name; }
);

// Four uneven IVF clusters written before per-cluster storage; dim 65 pads to 96.
INSTANTIATE_TEST_SUITE_P(
    PreIvfPerClusterStorage,
    HistoricalPersistenceTest,
    ::testing::Values(
        HistoricalFixtureCase{"pre-ivf-per-cluster-storage", "ivf4_l2", 96, 130, 4},
        HistoricalFixtureCase{"pre-ivf-per-cluster-storage", "ivf32_l2", 96, 130, 4}
    ),
    [](const auto& info) { return info.param.name; }
);

// The last IVF layout before format 2: RABQIDX1 version 2 and the HNSW sidecar.
INSTANTIATE_TEST_SUITE_P(
    V083,
    HistoricalPersistenceTest,
    ::testing::Values(
        HistoricalFixtureCase{"v0.8.3", "ivf4_flat_l2", 96, 130, 4},
        HistoricalFixtureCase{
            "v0.8.3", "ivf7_flatrabitq_ip", 96, 130, 4, ivf::InitializerType::FlatRaBitQ},
        HistoricalFixtureCase{
            "v0.8.3", "ivf4_hnsw_l2", 96, 130, 4, ivf::InitializerType::HNSW},
        HistoricalFixtureCase{
            "v0.8.3", "ivf32_hnsw_ip", 96, 130, 4, ivf::InitializerType::HNSW},
        HistoricalFixtureCase{"v0.8.3", "ivf1_flat_matrix_l2", 96, 130, 4},
        HistoricalFixtureCase{"v0.8.3", "hnsw1_l2", 96, 130},
        HistoricalFixtureCase{"v0.8.3", "hnsw5_ip", 96, 130},
        HistoricalFixtureCase{"v0.8.3", "hnsw9_l2", 96, 130},
        HistoricalFixtureCase{"v0.8.3", "qg0_ip", 96, 130},
        HistoricalFixtureCase{"v0.8.3", "qg4_l2", 96, 130},
        HistoricalFixtureCase{"v0.8.3", "qg8_ip", 96, 130},
        HistoricalFixtureCase{"v0.8.3", "qg4_matrix_l2", 96, 130}
    ),
    [](const auto& info) { return info.param.name; }
);

// Releases up to 0.9 offered a point-count IVF-RaBitQ constructor and construct, which
// 0.10 removes; the frozen files up to 0.8 were built with them. They stay usable: points
// can be added to every cluster and removed, the old points keep their search results, and
// saving keeps the seed unknown.
TEST(HistoricalPersistenceTest, EarlierIvfFilesAcceptAddRemoveSearchAndSave) {
    const struct {
        const char* directory;
        const char* name;
    } cases[] = {
        {"v0.5.2", "ivf4_l2"},
        {"v0.5.2", "ivf32_ip"},
        {"pre-ivf-per-cluster-storage", "ivf4_l2"},
        {"v0.8.3", "ivf4_flat_l2"},
        {"v0.8.3", "ivf7_flatrabitq_ip"},
        {"v0.8.3", "ivf4_hnsw_l2"},
        {"v0.8.3", "ivf32_hnsw_ip"},
        {"v0.8.3", "ivf1_flat_matrix_l2"},
    };
    const rabitq_test::TempFile output_file("historical_ivf_add_remove.index");
    const std::string& output = output_file.path();
    for (const auto& c : cases) {
        SCOPED_TRACE(std::string(c.directory) + "/" + c.name);
        const auto directory =
            std::filesystem::path(RABITQ_TEST_FIXTURE_ROOT) / c.directory;
        std::ifstream expected(directory / (std::string(c.name) + ".expected"));
        ASSERT_TRUE(expected.is_open());
        size_t count = 0, dim = 0, nq = 0, k = 0;
        expected >> count >> dim >> nq >> k;
        std::vector<float> queries(nq * dim);
        for (auto& value : queries) {
            expected >> value;
        }
        ASSERT_TRUE(expected.good());

        ivf::IVF index;
        index.load((directory / (std::string(c.name) + ".index")).string().c_str());
        ASSERT_FALSE(index.seed().has_value());
        const size_t stored = index.num_stored_points();
        const size_t live = index.num_points();
        const size_t clusters = index.num_clusters();
        // Search every cluster with room for every point, so each query returns all live
        // points in order and no estimate depends on what else is stored.
        const auto search_all = [&](const ivf::IVF& target) {
            const size_t width = target.num_stored_points();
            std::vector<PID> ids(nq * width);
            std::vector<float> distances(nq * width);
            target.search_batch(
                queries.data(), nq, width, clusters, ids.data(), distances.data()
            );
            return std::make_tuple(width, ids, distances);
        };
        // The results among the points the file stored, in order.
        const auto old_results = [&](const auto& results, PID excluded) {
            const auto& [width, ids, distances] = results;
            std::vector<std::vector<std::pair<PID, float>>> out(nq);
            for (size_t q = 0; q < nq; ++q) {
                for (size_t r = 0; r < width; ++r) {
                    const PID id = ids[q * width + r];
                    if (id < stored && id != excluded) {
                        out[q].emplace_back(id, distances[q * width + r]);
                    }
                }
            }
            return out;
        };
        const auto before = search_all(index);
        const PID removed_old = std::get<1>(before)[0];
        ASSERT_LT(removed_old, stored);
        const auto expected_old = old_results(before, removed_old);

        // A copy of every query in every cluster extends each cluster the file stored.
        std::vector<float> added;
        std::vector<PID> added_clusters;
        for (size_t cluster = 0; cluster < clusters; ++cluster) {
            added.insert(added.end(), queries.begin(), queries.end());
            added_clusters.insert(added_clusters.end(), nq, static_cast<PID>(cluster));
        }
        index.add(added.data(), added_clusters.size(), added_clusters.data(), false, 1);
        EXPECT_EQ(index.num_stored_points(), stored + added_clusters.size());
        const auto removed_new = static_cast<PID>(stored);  // query 0 in cluster 0
        const std::array<PID, 2> removed{removed_old, removed_new};
        EXPECT_EQ(index.remove(removed.data(), removed.size()), 2U);
        EXPECT_EQ(index.num_points(), live + added_clusters.size() - 2);

        const auto after = search_all(index);
        EXPECT_EQ(old_results(after, kPidMax), expected_old);
        const auto& [width, ids, distances] = after;
        for (size_t q = 0; q < nq; ++q) {
            const auto begin = ids.begin() + static_cast<std::ptrdiff_t>(q * width);
            const auto end = begin + static_cast<std::ptrdiff_t>(width);
            EXPECT_EQ(std::find(begin, end, removed_old), end);
            EXPECT_EQ(std::find(begin, end, removed_new), end);
            // An unremoved copy of the query is among its first k results. With one
            // cluster, query 0's only copy is the removed one.
            if (clusters == 1 && q == 0) {
                continue;
            }
            const auto top = begin + static_cast<std::ptrdiff_t>(k);
            EXPECT_TRUE(std::any_of(begin, top, [&](PID id) {
                return id >= stored && id != removed_new && (id - stored) % nq == q;
            }));
        }

        index.save(output.c_str());
        EXPECT_FALSE(
            rabitq_test::read_format2_file(
                output, rabitq_test::format2::IndexKind::Ivf, rabitq_test::kIvfSections
            )
                .header.seed.has_value()
        );
        ivf::IVF reloaded;
        reloaded.load(output.c_str());
        EXPECT_FALSE(reloaded.seed().has_value());
        EXPECT_EQ(reloaded.num_stored_points(), index.num_stored_points());
        EXPECT_EQ(reloaded.num_points(), index.num_points());
        EXPECT_EQ(search_all(reloaded), after);
    }
}

// Index format 2 as releases v0.9.0 and v0.10.0 wrote it, read through the supported index
// classes. The metric ends each name; IVF-RaBitQ and HNSW-RaBitQ files have points 0 and 32
// removed.
struct Format2FixtureCase {
    const char* release;  // the fixture directory, "v" and the writer version
    const char* name;
    uint32_t rotator_method;  // 1 FHT/Kac, 2 matrix, 3 FHT/block
};

void PrintTo(const Format2FixtureCase& value, std::ostream* output) {
    *output << value.release << '/' << value.name;
}

class Format2FixtureTest : public ::testing::TestWithParam<Format2FixtureCase> {};

TEST_P(Format2FixtureTest, LoadsSearchesAndResavesWithRecordedSettings) {
    namespace fs = std::filesystem;
    const std::string release = GetParam().release;
    const std::string name = GetParam().name;
    const fs::path directory = fs::path(RABITQ_TEST_FIXTURE_ROOT) / release;
    const auto path = (directory / (name + ".index")).string();
    std::ifstream expected(directory / (name + ".expected"));
    ASSERT_TRUE(expected.is_open());
    size_t count = 0, dim = 0, nq = 0, k = 0;
    expected >> count >> dim >> nq >> k;
    ASSERT_EQ(count, 130U);
    ASSERT_EQ(dim, 65U);
    ASSERT_EQ(nq, 3U);
    ASSERT_EQ(k, 5U);
    std::vector<float> queries(nq * dim), distances(nq * k), reference_distances(nq * k);
    std::vector<Id> ids(nq * k), reference_ids(nq * k);
    for (auto& value : queries) {
        expected >> value;
    }
    for (size_t i = 0; i < ids.size(); ++i) {
        expected >> reference_ids[i] >> reference_distances[i];
    }
    ASSERT_TRUE(expected.good());
    const auto ends_with = [&name](const std::string& suffix) {
        return name.size() >= suffix.size() &&
               name.compare(name.size() - suffix.size(), suffix.size(), suffix) == 0;
    };
    const MetricType metric =
        ends_with("_cosine") ? METRIC_COSINE : (ends_with("_ip") ? METRIC_IP : METRIC_L2);
    const rabitq_test::TempFile output("format2_" + name);
    const fs::path output_path = fs::u8path(output.path());
    using rabitq_test::format2::IndexKind;
    const bool is_ivf = name.find("ivf") == 0, is_hnsw = name.find("hnsw") == 0;
    const IndexKind kind =
        is_ivf ? IndexKind::Ivf : (is_hnsw ? IndexKind::Hnsw : IndexKind::SymphonyQg);
    const std::vector<uint32_t>& known_kinds =
        is_ivf ? rabitq_test::kIvfSections
               : (is_hnsw ? rabitq_test::kHnswSections : rabitq_test::kQgSections);
    // The fixture names its release as the writer, a resave the current library. Both
    // keep the stored rotation, which the codes rely on.
    const auto check_file = [&](const std::string& file, const std::string& writer) {
        auto contents = rabitq_test::read_format2_file(file, kind, known_kinds);
        EXPECT_EQ(contents.writer_version, writer);
        const std::string& rotator = contents.bytes(rabitq_test::format2::kRotatorSection);
        ASSERT_GE(rotator.size(), 44U);
        uint32_t method = 0;
        std::memcpy(&method, rotator.data() + 40, sizeof(method));
        EXPECT_EQ(method, GetParam().rotator_method);
    };
    // Loads the fixture, then the file it saves, and checks both.
    const auto exercise = [&](const auto& load, const auto& check, size_t removed) {
        for (const auto& source : {path, output.path()}) {
            check_file(
                source, source == path ? release.substr(1) : RABITQ_TEST_LIBRARY_VERSION
            );
            const auto index = load(source.c_str());
            EXPECT_EQ(index.dim(), dim);
            EXPECT_EQ(index.metric(), metric);
            ASSERT_TRUE(index.seed().has_value());
            EXPECT_EQ(*index.seed(), 42U);
            EXPECT_EQ(index.num_stored_points(), count);
            EXPECT_EQ(index.num_points(), count - removed);
            check(index);
            EXPECT_EQ(ids, reference_ids);
            for (size_t i = 0; i < ids.size(); ++i) {
                EXPECT_NEAR(
                    distances[i],
                    reference_distances[i],
                    2e-4F * std::max(1.0F, std::abs(reference_distances[i]))
                );
            }
            if (source == path) {
                index.save(output.path().c_str());
                const std::string saved = read_bytes(output_path);
                EXPECT_EQ(saved.substr(0, 8), "RABQINDX");
                index.save(output.path().c_str());
                EXPECT_TRUE(read_bytes(output_path) == saved);
            }
        }
        // The HNSW routing graph stays inside the file.
        EXPECT_FALSE(fs::exists(path + ".hnsw"));
        EXPECT_FALSE(fs::exists(fs::u8path(output.path() + ".hnsw")));
    };
    if (name.find("ivf") == 0) {
        const auto routing =
            name.find("_flatrabitq_") != std::string::npos
                ? ivf::Routing::FlatRaBitQ
                : (name.find("_hnsw_") != std::string::npos ? ivf::Routing::HNSW
                                                            : ivf::Routing::Flat);
        exercise(
            [](const char* file) { return IvfIndex::load(file); },
            [&](const IvfIndex& index) {
                EXPECT_EQ(index.routing(), routing);
                IvfSearchOptions options;
                options.nprobe = 4;
                index.search(queries.data(), nq, k, ids.data(), distances.data(), options);
            },
            2
        );
    } else {
        GraphSearchOptions options;
        options.ef_search = 64;
        if (name.find("hnsw") == 0) {
            exercise(
                [](const char* file) { return HnswIndex::load(file); },
                [&](const HnswIndex& index) {
                    EXPECT_EQ(index.M(), 8U);
                    EXPECT_EQ(index.ef_construction(), 64U);
                    index.search(
                        queries.data(), nq, k, ids.data(), distances.data(), options
                    );
                },
                2
            );
        } else {
            exercise(
                [](const char* file) { return SymqgIndex::load(file); },
                [&](const SymqgIndex& index) {
                    ASSERT_TRUE(index.ef_construction().has_value());
                    EXPECT_EQ(*index.ef_construction(), 64U);
                    ASSERT_TRUE(index.init().has_value());
                    EXPECT_EQ(*index.init(), symqg::QGInitialization::PiPNN);
                    index.search(
                        queries.data(), nq, k, ids.data(), distances.data(), options
                    );
                },
                0
            );
        }
    }
}

INSTANTIATE_TEST_SUITE_P(
    V090,
    Format2FixtureTest,
    ::testing::Values(
        Format2FixtureCase{"v0.9.0", "ivf4_flat_l2", 1},
        Format2FixtureCase{"v0.9.0", "ivf7_flatrabitq_cosine", 1},
        Format2FixtureCase{"v0.9.0", "ivf32_hnsw_ip", 1},
        Format2FixtureCase{"v0.9.0", "ivf1_flat_matrix_l2", 2},
        Format2FixtureCase{"v0.9.0", "hnsw1_l2", 1},
        Format2FixtureCase{"v0.9.0", "hnsw5_cosine", 1},
        Format2FixtureCase{"v0.9.0", "hnsw9_ip", 1},
        Format2FixtureCase{"v0.9.0", "qg32_ip", 1},
        Format2FixtureCase{"v0.9.0", "qg4_cosine", 1},
        Format2FixtureCase{"v0.9.0", "qg8_l2", 1},
        Format2FixtureCase{"v0.9.0", "qg4_matrix_l2", 2}
    ),
    [](const auto& info) { return std::string(info.param.name); }
);

// The FHT/block rotator that 0.10 writes into new indexes.
INSTANTIATE_TEST_SUITE_P(
    V0100,
    Format2FixtureTest,
    ::testing::Values(
        Format2FixtureCase{"v0.10.0", "ivf4_flat_l2", 3},
        Format2FixtureCase{"v0.10.0", "ivf7_flatrabitq_cosine", 3},
        Format2FixtureCase{"v0.10.0", "ivf32_hnsw_ip", 3},
        Format2FixtureCase{"v0.10.0", "hnsw1_l2", 3},
        Format2FixtureCase{"v0.10.0", "hnsw5_cosine", 3},
        Format2FixtureCase{"v0.10.0", "hnsw9_ip", 3},
        Format2FixtureCase{"v0.10.0", "qg32_ip", 3},
        Format2FixtureCase{"v0.10.0", "qg4_cosine", 3},
        Format2FixtureCase{"v0.10.0", "qg8_l2", 3}
    ),
    [](const auto& info) { return std::string(info.param.name); }
);
// Damaged headers of the earlier layouts that pass the size checks raise FormatError
// rather than the errors of the code that would use them.
TEST(HistoricalPersistenceTest, MalformedEarlierHeadersRaiseFormatError) {
    namespace fs = std::filesystem;
    const fs::path path =
        fs::temp_directory_path() / rabitq_test::process_unique("historical_header");
    struct Case {
        const char* fixture;
        size_t keep_bytes;                                 // 0 keeps the whole file
        std::vector<std::pair<size_t, uint64_t>> patches;  // little-endian u64 fields
        const char* message;
    };
    const uint64_t huge = uint64_t{1} << 62;
    const Case cases[] = {
        // RABQIDX1 v2: the stream fails inside the fixed header.
        {"ivf4_flat_l2", 20, {}, "IVF index file is truncated"},
        // An FHT/Kac dimension below 64 at offset 36.
        {"ivf4_flat_l2",
         0,
         {{36, 32}},
         "Invalid IVF rotator dimensions: Unsupported dimension for FhtKacRotator"},
        // SymphonyQG quantized layout: dimension at 28, padded dimension at 36.
        {"qg4_l2",
         0,
         {{28, 33}},
         "QuantizedGraph file is invalid: Unsupported dimension for FhtKacRotator"},
        {"qg4_l2",
         0,
         {{28, huge}, {36, huge}},
         "QuantizedGraph file describes records too large to address"},
        // The headerless raw layout: dimension at 16, padded dimension at 24.
        {"qg0_ip",
         0,
         {{16, huge}, {24, huge}},
         "QuantizedGraph file describes records too large to address"},
        // The HNSW-RaBitQ layout: an FHT/Kac dimension below 64 at offset 16.
        {"hnsw1_l2", 0, {{16, 63}}, "HNSW index file is invalid or truncated"},
    };
    for (const auto& c : cases) {
        SCOPED_TRACE(c.message);
        fs::copy_file(
            fs::path(RABITQ_TEST_FIXTURE_ROOT) / "v0.8.3" /
                (std::string(c.fixture) + ".index"),
            path,
            fs::copy_options::overwrite_existing
        );
        if (c.keep_bytes != 0) {
            fs::resize_file(path, c.keep_bytes);
        }
        {
            std::fstream file(path, std::ios::binary | std::ios::in | std::ios::out);
            for (const auto& [offset, value] : c.patches) {
                file.seekp(static_cast<std::streamoff>(offset));
                for (size_t i = 0; i < sizeof(uint64_t); ++i) {
                    file.put(static_cast<char>(value >> (8 * i)));
                }
            }
        }
        const std::string file = path.string();
        try {
            if (c.fixture[0] == 'i') {
                ivf::IVF index;
                index.load(file.c_str());
            } else if (c.fixture[0] == 'h') {
                hnsw::HierarchicalNSW index;
                index.load(file.c_str());
            } else {
                symqg::QuantizedGraph<float> index;
                index.load(file.c_str());
            }
            ADD_FAILURE() << "accepted";
        } catch (const FormatError& error) { EXPECT_STREQ(error.what(), c.message); }
    }
    fs::remove(path);
}

// The earlier layouts store the rotator type as a byte and predate FHT/block rotation,
// so its value (2) is rejected rather than read with an FHT/Kac-sized rotator, and so is
// a value that is no rotator type (3).
TEST(HistoricalPersistenceTest, EarlierLayoutsRejectFhtBlockRotatorType) {
    namespace fs = std::filesystem;
    const fs::path path =
        fs::temp_directory_path() / rabitq_test::process_unique("historical_rotator");
    struct Case {
        const char* fixture;
        size_t offset;  // the rotator type byte
        const char* message;
    };
    const Case cases[] = {
        {"ivf4_flat_l2", 60, "Invalid IVF rotator type"},
        {"qg4_l2", 48, "QuantizedGraph rotator type is invalid"},
        {"qg0_ip", 36, "QuantizedGraph rotator type is invalid"},
    };
    for (const auto& [c, stored] :
         {std::pair{cases[0], 2},
          std::pair{cases[1], 2},
          std::pair{cases[2], 2},
          std::pair{cases[0], 3},
          std::pair{cases[1], 3},
          std::pair{cases[2], 3}}) {
        SCOPED_TRACE(::testing::Message() << c.fixture << " " << stored);
        fs::copy_file(
            fs::path(RABITQ_TEST_FIXTURE_ROOT) / "v0.8.3" /
                (std::string(c.fixture) + ".index"),
            path,
            fs::copy_options::overwrite_existing
        );
        {
            std::fstream file(path, std::ios::binary | std::ios::in | std::ios::out);
            file.seekg(static_cast<std::streamoff>(c.offset));
            ASSERT_EQ(file.get(), static_cast<int>(RotatorType::FhtKacRotator));
            file.seekp(static_cast<std::streamoff>(c.offset));
            file.put(static_cast<char>(stored));
        }
        const std::string file = path.string();
        try {
            if (c.fixture[0] == 'i') {
                ivf::IVF index;
                index.load(file.c_str());
            } else {
                symqg::QuantizedGraph<float> index;
                index.load(file.c_str());
            }
            ADD_FAILURE() << "accepted";
        } catch (const FormatError& error) { EXPECT_STREQ(error.what(), c.message); }
    }
    fs::remove(path);
}

// Truncated files of the earlier layouts raise FormatError like format-2 files.
TEST(HistoricalPersistenceTest, TruncatedEarlierFilesRaiseFormatError) {
    namespace fs = std::filesystem;
    const fs::path path =
        fs::temp_directory_path() / rabitq_test::process_unique("historical_truncated");
    for (const char* name : {"ivf4_flat_l2", "hnsw1_l2", "qg4_l2"}) {
        SCOPED_TRACE(name);
        fs::copy_file(
            fs::path(RABITQ_TEST_FIXTURE_ROOT) / "v0.8.3" / (std::string(name) + ".index"),
            path,
            fs::copy_options::overwrite_existing
        );
        fs::resize_file(path, fs::file_size(path) / 2);
        const std::string file = path.string();
        if (name[0] == 'i') {
            ivf::IVF index;
            EXPECT_THROW(index.load(file.c_str()), FormatError);
        } else if (name[0] == 'h') {
            hnsw::HierarchicalNSW index;
            EXPECT_THROW(index.load(file.c_str()), FormatError);
        } else {
            symqg::QuantizedGraph<float> index;
            EXPECT_THROW(index.load(file.c_str()), FormatError);
        }
    }
    // A metric byte that is neither L2 nor IP, at offset 61 of an RABQIDX1 v2 file.
    fs::copy_file(
        fs::path(RABITQ_TEST_FIXTURE_ROOT) / "v0.8.3" / "ivf4_flat_l2.index",
        path,
        fs::copy_options::overwrite_existing
    );
    {
        std::fstream file(path, std::ios::binary | std::ios::in | std::ios::out);
        file.seekp(61);
        file.put(static_cast<char>(2));
    }
    ivf::IVF bad_metric;
    try {
        bad_metric.load(path.string().c_str());
        ADD_FAILURE() << "an invalid metric was loaded";
    } catch (const FormatError& error) {
        EXPECT_STREQ(error.what(), "Invalid IVF index metadata");
    }
    // Metric byte 2, METRIC_COSINE in memory, never appears in these layouts.
    const struct {
        const char* name;
        std::streamoff offset;
        const char* message;
    } graph_metrics[] = {
        {"hnsw5_ip", 48, "HNSW index file is invalid or truncated"},
        {"qg8_ip", 49, "Metric type must be METRIC_L2 or METRIC_IP"},
        {"qg0_ip", 37, "Metric type must be METRIC_L2 or METRIC_IP"},
    };
    for (const auto& c : graph_metrics) {
        SCOPED_TRACE(c.name);
        fs::copy_file(
            fs::path(RABITQ_TEST_FIXTURE_ROOT) / "v0.8.3" /
                (std::string(c.name) + ".index"),
            path,
            fs::copy_options::overwrite_existing
        );
        {
            std::fstream file(path, std::ios::binary | std::ios::in | std::ios::out);
            file.seekg(c.offset);
            ASSERT_EQ(file.get(), 1);  // the IP metric byte
            file.seekp(c.offset);
            file.put(static_cast<char>(2));
        }
        try {
            if (c.name[0] == 'h') {
                hnsw::HierarchicalNSW index;
                index.load(path.string().c_str());
            } else {
                symqg::QuantizedGraph<float> index;
                index.load(path.string().c_str());
            }
            ADD_FAILURE() << "an invalid metric was loaded";
        } catch (const FormatError& error) { EXPECT_STREQ(error.what(), c.message); }
    }
    fs::remove(path);
    ivf::IVF missing;
    try {
        missing.load((path.string() + ".missing").c_str());
        ADD_FAILURE() << "a missing file was loaded";
    } catch (const FormatError&) {
        ADD_FAILURE() << "a missing file is not a format error";
    } catch (const std::runtime_error&) {  // "IVF cannot open index file: ..."
    }
}

// The checks of the SymphonyQG layout before format 2, on a copy of its v0.8.3 file.
TEST(HistoricalPersistenceTest, RejectsMalformedEarlierGraphFilesWithoutChangingTarget) {
    namespace fs = std::filesystem;
    const fs::path fixture = fs::path(RABITQ_TEST_FIXTURE_ROOT) / "v0.8.3" / "qg4_l2.index";
    const fs::path path =
        fs::temp_directory_path() / rabitq_test::process_unique("historical_qg_malformed");
    symqg::QuantizedGraph<float> target(65, 64, 32, METRIC_IP);
    const auto load_patched = [&](std::streamoff offset, size_t value) {
        fs::copy_file(fixture, path, fs::copy_options::overwrite_existing);
        {
            std::fstream file(path, std::ios::binary | std::ios::in | std::ios::out);
            ASSERT_TRUE(file.is_open());
            file.seekp(offset);
            file.write(reinterpret_cast<const char*>(&value), sizeof(value));
            ASSERT_TRUE(file.good());
        }
        target.load(path.string().c_str());
    };
    // After the magic and version: point count, degree, dimension, padded dimension.
    constexpr std::streamoff kPointCountOffset = sizeof(uint64_t) + sizeof(uint32_t);
    constexpr std::streamoff kPaddedDimensionOffset =
        kPointCountOffset + 3 * sizeof(size_t);
    try {
        load_patched(kPaddedDimensionOffset, 100);
        ADD_FAILURE() << "an invalid padded dimension was accepted";
    } catch (const std::runtime_error& error) {
        EXPECT_STREQ(error.what(), "QuantizedGraph file has an invalid padded dimension");
    }
    EXPECT_THROW(
        load_patched(kPointCountOffset, std::numeric_limits<size_t>::max()), FormatError
    );
    EXPECT_EQ(target.num_vertices(), 65U);
    EXPECT_EQ(target.metric_type(), METRIC_IP);
    fs::remove(path);
}

// The checks of the HNSW-RaBitQ layout before format 2, on a copy of its v0.8.3 file.
TEST(HistoricalPersistenceTest, RejectsMalformedEarlierHnswFilesWithoutChangingTarget) {
    namespace fs = std::filesystem;
    const fs::path fixture =
        fs::path(RABITQ_TEST_FIXTURE_ROOT) / "v0.8.3" / "hnsw5_ip.index";
    const fs::path path = fs::temp_directory_path() /
                          rabitq_test::process_unique("historical_hnsw_malformed");
    hnsw::HierarchicalNSW target;
    target.load(fixture.string().c_str());
    const auto expect_rejected = [&](const auto& damage) {
        fs::copy_file(fixture, path, fs::copy_options::overwrite_existing);
        damage();
        try {
            target.load(path.string().c_str());
            ADD_FAILURE() << "a damaged file was accepted";
        } catch (const std::runtime_error& error) {
            EXPECT_STREQ(error.what(), "HNSW index file is invalid or truncated");
        }
        EXPECT_EQ(target.num_stored_points(), 130U);
    };
    // The capacity is the first field.
    expect_rejected([&] {
        std::fstream file(path, std::ios::binary | std::ios::in | std::ios::out);
        const size_t capacity = 1;
        file.write(reinterpret_cast<const char*>(&capacity), sizeof(capacity));
    });
    expect_rejected([&] { fs::resize_file(path, fs::file_size(path) - 1); });
    fs::remove(path);
}

// What a fixture holds, checked after every load of it.
struct LoadedFixture {
    std::string name;  // under RABITQ_TEST_FIXTURE_ROOT, without ".index"
    size_t nbits;
    MetricType metric;
    std::optional<uint32_t> seed;
    size_t num_points;  // 130 stored, minus the removed ones
};

constexpr uint32_t kReadOnlyCopySeed = 7;

// The kind and the bytes of each section of a format-2 file.
std::vector<std::pair<uint32_t, std::string>> format2_sections(
    const std::string& path,
    rabitq_test::format2::IndexKind kind,
    const std::vector<uint32_t>& known_kinds
) {
    std::vector<std::pair<uint32_t, std::string>> sections;
    for (const auto& [section, bytes] :
         rabitq_test::read_format2_file(path, kind, known_kinds).sections) {
        sections.emplace_back(section.kind, bytes);
    }
    return sections;
}

// Loads every fixture over an index that holds another one, or a copy of the last one that
// is read-only, and then fails to load damaged copies of each: truncated, and for format 2
// with its last section, which readers check last, overwritten. `nbits` returns the code
// width of an index and `search` results to compare.
template <class Index, class Bits, class Search>
void expect_loads_replace_all_or_nothing(
    rabitq_test::format2::IndexKind kind,
    const std::vector<uint32_t>& known_kinds,
    const std::vector<LoadedFixture>& fixtures,
    const Bits& nbits,
    const Search& search
) {
    namespace fs = std::filesystem;
    const rabitq_test::TempFile read_only_file("load_read_only.index");
    const rabitq_test::TempFile damaged_file("load_damaged.index");
    const rabitq_test::TempFile saved_file("load_saved.index");
    std::vector<std::string> files;
    for (const auto& fixture : fixtures) {
        files.push_back(
            (fs::path(RABITQ_TEST_FIXTURE_ROOT) / (fixture.name + ".index")).string()
        );
    }
    // The copy also has a seed that differs from every default.
    fs::copy_file(files.back(), fs::u8path(read_only_file.path()));
    rabitq_test::patch_format2_header(read_only_file.path(), 24, 1, 8);
    rabitq_test::patch_format2_header(read_only_file.path(), 80, kReadOnlyCopySeed, 8);
    files.push_back(read_only_file.path());

    const auto state = [&](const Index& index) {
        std::string saved;
        try {
            index.save(saved_file.path().c_str());
            saved = read_bytes(fs::u8path(saved_file.path()));
        } catch (const std::logic_error& error) { saved = error.what(); }  // read-only
        const auto seed = index.seed();
        return std::make_tuple(
            nbits(index),
            index.num_points(),
            index.num_stored_points(),
            index.max_elements(),
            index.dimension(),
            index.metric_type(),
            seed.has_value() ? std::optional<uint64_t>(*seed) : std::nullopt,
            saved,
            search(index)
        );
    };
    for (size_t i = 0; i < files.size(); ++i) {
        const auto& file = files[i];
        LoadedFixture facts = fixtures[std::min(i, fixtures.size() - 1)];
        if (i == fixtures.size()) {
            facts.seed = kReadOnlyCopySeed;
        }
        SCOPED_TRACE(file);
        Index fresh;
        fresh.load(file.c_str());
        const auto expected = state(fresh);
        EXPECT_EQ(std::get<0>(expected), facts.nbits);
        EXPECT_EQ(std::get<1>(expected), facts.num_points);
        EXPECT_EQ(std::get<2>(expected), 130U);
        EXPECT_EQ(std::get<4>(expected), 65U);
        EXPECT_EQ(std::get<5>(expected), facts.metric);
        EXPECT_EQ(
            std::get<6>(expected),
            facts.seed.has_value() ? std::optional<uint64_t>(*facts.seed) : std::nullopt
        );
        // Only the read-only copy refuses to save.
        const std::string& saved = std::get<7>(expected);
        if (i == fixtures.size()) {
            EXPECT_NE(saved.find("so it cannot save"), std::string::npos) << saved;
        } else {
            EXPECT_EQ(saved.substr(0, 8), "RABQINDX");
        }
        const bool format2 = read_bytes(file).substr(0, 8) == "RABQINDX";
        if (format2 && i < fixtures.size()) {
            // Saving gives back what the release wrote.
            EXPECT_TRUE(
                format2_sections(saved_file.path(), kind, known_kinds) ==
                format2_sections(file, kind, known_kinds)
            );
        }
        for (const auto& previous : files) {
            SCOPED_TRACE(previous);
            Index index;
            index.load(previous.c_str());
            EXPECT_EQ(state(index) == expected, previous == file);
            index.load(file.c_str());
            EXPECT_TRUE(state(index) == expected);
        }
        for (const auto& source : files) {
            SCOPED_TRACE(source);
            const fs::path damaged = fs::u8path(damaged_file.path());
            fs::copy_file(source, damaged, fs::copy_options::overwrite_existing);
            fs::resize_file(damaged, fs::file_size(damaged) - 1);
            EXPECT_THROW(fresh.load(damaged_file.path().c_str()), FormatError);
            EXPECT_TRUE(state(fresh) == expected);
            if (read_bytes(source).substr(0, 8) == "RABQINDX") {
                auto contents = rabitq_test::read_format2_file(source, kind, known_kinds);
                std::string& last = contents.sections.back().second;
                last.assign(last.size(), '\xff');
                // The writer refuses feature bits it does not know; set them afterwards.
                const uint64_t read_only = contents.header.ro_compat_features;
                contents.header.ro_compat_features = 0;
                rabitq_test::write_format2_file(damaged_file.path(), contents);
                if (read_only != 0) {
                    rabitq_test::patch_format2_header(
                        damaged_file.path(), 24, read_only, 8
                    );
                }
                EXPECT_THROW(fresh.load(damaged_file.path().c_str()), FormatError);
                EXPECT_TRUE(state(fresh) == expected);
            }
        }
    }
}

TEST(HistoricalPersistenceTest, LoadsReplaceAllOfAnIndexOrNothing) {
    constexpr size_t kQueries = 3, kDim = 65, kTop = 5;
    std::mt19937 generator(17);
    std::normal_distribution<float> normal;
    std::vector<float> queries(kQueries * kDim);
    for (auto& value : queries) {
        value = normal(generator);
    }
    std::vector<PID> ids(kQueries * kTop);
    std::vector<float> distances(kQueries * kTop);
    const auto bits = [](const auto& index) { return index.nbits(); };
    expect_loads_replace_all_or_nothing<ivf::IVF>(
        rabitq_test::format2::IndexKind::Ivf,
        rabitq_test::kIvfSections,
        {{"v0.9.0/ivf7_flatrabitq_cosine", 7, METRIC_COSINE, 42, 128},
         {"v0.8.3/ivf32_hnsw_ip", 32, METRIC_IP, std::nullopt, 129},
         {"v0.9.0/ivf4_flat_l2", 4, METRIC_L2, 42, 128}},
        bits,
        [&](const ivf::IVF& index) {
            index.search_batch(
                queries.data(), kQueries, kTop, 4, ids.data(), distances.data()
            );
            return std::make_pair(ids, distances);
        }
    );
    expect_loads_replace_all_or_nothing<hnsw::HierarchicalNSW>(
        rabitq_test::format2::IndexKind::Hnsw,
        rabitq_test::kHnswSections,
        {{"v0.9.0/hnsw5_cosine", 5, METRIC_COSINE, 42, 128},
         {"v0.8.3/hnsw1_l2", 1, METRIC_L2, std::nullopt, 129},
         {"v0.9.0/hnsw9_ip", 9, METRIC_IP, 42, 128}},
        bits,
        [&](const hnsw::HierarchicalNSW& index) {
            return index.search(queries.data(), kQueries, kTop, 64, 1);
        }
    );
    expect_loads_replace_all_or_nothing<symqg::QuantizedGraph<float>>(
        rabitq_test::format2::IndexKind::SymphonyQg,
        rabitq_test::kQgSections,
        {{"v0.9.0/qg4_cosine", 4, METRIC_COSINE, 42, 130},
         {"v0.8.3/qg0_ip", 0, METRIC_IP, std::nullopt, 130},
         {"v0.9.0/qg8_l2", 8, METRIC_L2, 42, 130}},
        [](const symqg::QuantizedGraph<float>& index) { return index.quantization_bits(); },
        [&](const symqg::QuantizedGraph<float>& index) {
            index.search_batch_with_ef(
                queries.data(), kQueries, kTop, ids.data(), distances.data(), 64, 1
            );
            return std::make_pair(ids, distances);
        }
    );
}

// Releases up to 0.9 saved files in which points are not in the slots of their labels: a
// multi-threaded first add, or construct, took slots in thread order. No frozen fixture has
// such labels, so this reverses them in a copy of a v0.8.3 file, whose header gives the
// record layout.
TEST(HistoricalPersistenceTest, HnswIndexLooksClustersUpByLabelInEarlierLayouts) {
    namespace fs = std::filesystem;
    const fs::path directory = fs::path(RABITQ_TEST_FIXTURE_ROOT) / "v0.8.3";
    const fs::path path = fs::temp_directory_path() /
                          rabitq_test::process_unique("historical_hnsw_reversed_labels");
    fs::copy_file(directory / "hnsw1_l2.index", path, fs::copy_options::overwrite_existing);
    std::fstream file(path, std::ios::binary | std::ios::in | std::ios::out);
    const auto read_at = [&](size_t offset, auto& value) {
        file.seekg(static_cast<std::streamoff>(offset));
        file.read(reinterpret_cast<char*>(&value), sizeof(value));
    };
    // Header offsets of the layout before format 2 (see read_legacy).
    uint64_t count = 0, padded_dim = 0, num_clusters = 0, links_bytes = 0, record_bytes = 0;
    uint32_t label_offset = 0;
    read_at(8, count);
    read_at(24, padded_dim);
    read_at(32, num_clusters);
    read_at(65, links_bytes);  // the cluster ID follows the level-0 links
    read_at(89, label_offset);
    read_at(93, record_bytes);
    const uint64_t records = 157 + (num_clusters * padded_dim * sizeof(float));
    ASSERT_EQ(count, 130U);
    std::vector<PID> clusters(count);  // by slot, with the removal mark
    for (uint64_t slot = 0; slot < count; ++slot) {
        PID label = 0;
        read_at(records + (slot * record_bytes) + label_offset, label);
        ASSERT_EQ(label, slot);
        read_at(records + (slot * record_bytes) + links_bytes, clusters[slot]);
        const auto reversed = static_cast<PID>(count - 1 - slot);
        file.seekp(
            static_cast<std::streamoff>(records + (slot * record_bytes) + label_offset)
        );
        file.write(reinterpret_cast<const char*>(&reversed), sizeof(reversed));
    }
    ASSERT_TRUE(file.good());
    file.close();
    // The file's clusters by slot: slot 0 (removed) is in 1, 1..32 in 2, 33..129 in 3.
    constexpr PID kRemovedMask = 0x80000000U;
    EXPECT_EQ(clusters[0], 1U | kRemovedMask);
    EXPECT_EQ(clusters[1], 2U);
    EXPECT_EQ(clusters[32], 2U);
    EXPECT_EQ(clusters[33], 3U);
    EXPECT_EQ(clusters[129], 3U);

    HnswIndex index = HnswIndex::load(path.string().c_str());
    for (uint64_t label = 0; label < count; ++label) {
        EXPECT_EQ(
            index.cluster_id_of(static_cast<Id>(label)),
            clusters[count - 1 - label] & ~kRemovedMask
        ) << label;
    }
    EXPECT_EQ(index.cluster_id_of(129), 1U);  // removed, on slot 0

    // The recorded queries find the same points under their new labels. The top 5
    // distances of these queries have no ties, so the order cannot change with the
    // labels, which break ties.
    std::ifstream expected(directory / "hnsw1_l2.expected");
    size_t expected_count = 0, dim = 0, num_queries = 0, k = 0;
    expected >> expected_count >> dim >> num_queries >> k;
    ASSERT_EQ(expected_count, count);
    std::vector<float> queries(num_queries * dim);
    for (auto& value : queries) {
        expected >> value;
    }
    std::vector<Id> reference_ids(num_queries * k), ids(num_queries * k);
    std::vector<float> reference_distances(num_queries * k), distances(num_queries * k);
    for (size_t i = 0; i < reference_ids.size(); ++i) {
        expected >> reference_ids[i] >> reference_distances[i];
    }
    ASSERT_TRUE(expected.good());
    const HnswIndex original =
        HnswIndex::load((directory / "hnsw1_l2.index").string().c_str());
    original.search(queries.data(), num_queries, k, ids.data(), distances.data());
    ASSERT_EQ(ids, reference_ids);
    const auto unchanged_distances = distances;
    index.search(queries.data(), num_queries, k, ids.data(), distances.data());
    for (size_t i = 0; i < ids.size(); ++i) {
        EXPECT_EQ(ids[i], static_cast<Id>(count) - 1 - reference_ids[i]);
    }
    EXPECT_EQ(distances, unchanged_distances);

    const Id removed[] = {129};
    EXPECT_EQ(index.remove(removed, 1), 0U);

    // Slot 129 has label 0 now, so slot 0 cannot have it too.
    file.open(path, std::ios::binary | std::ios::in | std::ios::out);
    file.seekp(static_cast<std::streamoff>(records + label_offset));
    const PID repeated = 0;
    file.write(reinterpret_cast<const char*>(&repeated), sizeof(repeated));
    file.close();
    EXPECT_THROW(static_cast<void>(HnswIndex::load(path.string().c_str())), FormatError);
    fs::remove(path);
}

// Files before format 2 keep the HNSW routing graph in <index>.hnsw; loading reads it
// from there, through the same path conversion as the index file.
TEST(HistoricalPersistenceTest, LoadsTheHnswSidecarOfEarlierLayouts) {
    namespace fs = std::filesystem;
    const fs::path fixture =
        fs::path(RABITQ_TEST_FIXTURE_ROOT) / "v0.8.3" / "ivf4_hnsw_l2.index";
    const fs::path directory =
        fs::temp_directory_path() /
        fs::u8path(rabitq_test::process_unique(u8"historical_sidecar_\u6d4b\u8bd5"));
    fs::create_directories(directory);
    const fs::path index_path = directory / fs::u8path(u8"\u7d22\u5f15.index");
    const fs::path sidecar = fs::path(index_path.native() + fs::path(".hnsw").native());
    fs::copy_file(fixture, index_path);
    const std::string path = index_path.u8string();

    ivf::IVF index;
    try {
        index.load(path.c_str());
        ADD_FAILURE() << "an HNSW-routed file without its sidecar was accepted";
    } catch (const std::runtime_error& error) {
        EXPECT_STREQ(error.what(), "Cannot open HNSW centroid sidecar");
    }

    // A graph of another dimension does not fit the index.
    {
        std::vector<float> centroids(4 * 128, 0.5F);
        ivf::HNSWInitializer other(128, 4);
        other.add_vectors(centroids.data(), 1);
        std::ofstream output(sidecar, std::ios::binary);
        other.write(output);
    }
    try {
        index.load(path.c_str());
        ADD_FAILURE() << "a mismatched sidecar was accepted";
    } catch (const std::runtime_error& error) {
        EXPECT_STREQ(error.what(), "HNSW centroid layout does not match IVF dimension");
    }

    fs::copy_file(
        fs::path(fixture.native() + fs::path(".hnsw").native()),
        sidecar,
        fs::copy_options::overwrite_existing
    );
    ASSERT_NO_THROW(index.load(path.c_str()));
    EXPECT_EQ(index.initializer_type(), ivf::InitializerType::HNSW);
    EXPECT_EQ(index.num_points(), 129U);
    fs::remove_all(directory);
}

}  // namespace
}  // namespace rabitqlib
