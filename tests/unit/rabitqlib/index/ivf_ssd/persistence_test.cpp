#include "ivf_ssd/persistence.hpp"

#include <fcntl.h>
#include <gtest/gtest.h>
#include <sys/stat.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <ios>
#include <limits>
#include <memory>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <typeinfo>
#include <utility>
#include <vector>

#include "blob.hpp"
#include "crc32.hpp"
#include "direct_io.hpp"
#include "format2_file.hpp"
#include "ivf_ssd/engine.hpp"
#include "ivf_ssd/layout.hpp"
#include "ivf_ssd/routing.hpp"
#include "ivf_ssd_test_access.hpp"
#include "ivf_ssd_test_data.hpp"
#include "rabitqlib/core/rotator.hpp"
#include "rabitqlib/index/format_error.hpp"
#include "rabitqlib/index/ivf_ssd_index.hpp"
#include "rabitqlib/index/training.hpp"
#include "temp_file.hpp"

namespace rabitqlib::ivf_ssd::detail {
namespace {
namespace f2 = index_detail::format2;
using rabitq_test::file_bytes;

constexpr size_t kDim = 100;
constexpr size_t kPaddedDim = 128;
constexpr uint32_t kSeed = 7;
constexpr uint64_t kBuildId = 0x0123456789ABCDEFULL;
const std::vector<uint64_t> kClusterSizes = {3, 0, 40, 7};
constexpr uint64_t kNumPoints = 50;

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

void expect_load_error(const std::string& path, const std::string& message) {
    expect_error<FormatError>(
        [&] { static_cast<void>(IvfSsdIndex::load(path.c_str())); }, message
    );
}

uint32_t header_page_crc(const uint8_t* page) {
    const std::array<uint8_t, 4> zero{};
    const uint32_t crc = rabitqlib::detail::crc32(page, kPageBytes - 4);
    return rabitqlib::detail::crc32(zero.data(), zero.size(), crc);
}

// A router with the given sections, for writing main files without the routing module.
class FakeRouter final : public Router {
   public:
    FakeRouter(
        std::vector<std::pair<uint32_t, uint32_t>> kinds_and_flags,
        std::vector<std::string> bytes
    )
        : kinds_and_flags_(std::move(kinds_and_flags)), bytes_(std::move(bytes)) {}

    [[nodiscard]] Routing routing() const override { return Routing::Flat; }
    [[nodiscard]] size_t num_inner_clusters() const override { return 0; }
    [[nodiscard]] std::unique_ptr<RoutingScratch> make_scratch() const override {
        return std::make_unique<RoutingScratch>();
    }
    void route(
        const float* /*rotated_query*/,
        size_t /*nprobe*/,
        size_t /*inner_nprobe*/,
        RoutingScratch& /*scratch*/,
        std::vector<Probe>& /*probes*/
    ) const override {
        throw std::logic_error("FakeRouter does not route");
    }
    void assign(
        const float* /*rotated_points*/,
        size_t /*num_points*/,
        size_t /*num_threads*/,
        PID* /*cluster_ids*/
    ) const override {
        throw std::logic_error("FakeRouter does not assign");
    }
    [[nodiscard]] uint64_t memory_bytes() const override { return 0; }
    [[nodiscard]] std::vector<f2::SectionWrite> sections() const override {
        std::vector<f2::SectionWrite> sections;
        for (size_t i = 0; i < bytes_.size(); ++i) {
            const std::string& data = bytes_[i];
            sections.push_back(
                {kinds_and_flags_[i].first,
                 kinds_and_flags_[i].second,
                 data.size(),
                 [&data](f2::SectionSink& sink) { sink.write(data.data(), data.size()); }}
            );
        }
        return sections;
    }

   private:
    std::vector<std::pair<uint32_t, uint32_t>> kinds_and_flags_;
    std::vector<std::string> bytes_;
};

std::string pattern(size_t size, uint8_t first) {
    std::string bytes(size, '\0');
    for (size_t i = 0; i < size; ++i) {
        bytes[i] = static_cast<char>(static_cast<uint8_t>(first + (i * 37)));
    }
    return bytes;
}

struct MainFile {
    Layout layout;
    ClusterTable clusters;
    std::unique_ptr<Rotator<float>> rotator;
    FloatStorage rotated_centers;
    ByteStorage codes;
    IdArray ids;
    std::unique_ptr<FakeRouter> router;
    MetricType metric = METRIC_L2;
    Params params;
    CompanionEntry companion;
    std::vector<std::string> router_sections;

    void write(const std::string& path) const {
        MainFileContents contents;
        contents.layout = &layout;
        contents.clusters = &clusters;
        contents.metric = metric;
        contents.seed = kSeed;
        contents.rotator = rotator.get();
        contents.rotated_centers = rotated_centers.data();
        contents.router = router.get();
        contents.codes = codes.data();
        contents.ids = &ids;
        contents.params = params;
        contents.companion = companion;
        std::ofstream output = open_main_file(path);
        write_main_file(path, output, contents);
    }
};

struct MainFileCase {
    MetricType metric;
    Routing routing;
    size_t nbits;
    std::optional<RawType> raw_type;
    unsigned id_bits;
};

MainFile make_main_file(const MainFileCase& c) {
    MainFile file;
    file.metric = c.metric;
    const size_t mem_dim = c.nbits == 9 ? 64 : kPaddedDim;
    file.layout = make_layout(kDim, kPaddedDim, c.nbits, mem_dim, c.raw_type);
    file.clusters =
        make_cluster_table(file.layout, kClusterSizes.data(), kClusterSizes.size());
    file.rotator.reset(
        choose_rotator<float>(kDim, RotatorType::FhtBlockRotator, kPaddedDim, kSeed)
    );
    std::mt19937 rng(5);
    std::normal_distribution<float> normal;
    file.rotated_centers.resize(kClusterSizes.size() * kPaddedDim);
    for (float& value : file.rotated_centers) {
        value = normal(rng);
    }
    file.codes.resize(file.clusters.code_bytes);
    for (char& byte : file.codes) {
        byte = static_cast<char>(rng());
    }
    file.ids = IdArray(c.id_bits, kNumPoints);
    for (size_t i = 0; i < kNumPoints; ++i) {
        file.ids.set(i, (i * 7) % kNumPoints);
    }
    size_t num_inner_clusters = 0;
    std::vector<std::pair<uint32_t, uint32_t>> kinds;
    if (c.routing == Routing::HNSW) {
        kinds = {{kHnswRoutingSection, f2::kSectionRequired}};
        file.router_sections = {pattern(100, 3)};
    } else if (c.routing == Routing::IRQ) {
        num_inner_clusters = 2;
        kinds = {
            {kIrqSizesSection, f2::kSectionRequired | f2::kSectionChecksummed},
            {kIrqRoutingSection, f2::kSectionRequired}};
        file.router_sections = {pattern(24, 5), pattern(80, 7)};
    }
    file.router = std::make_unique<FakeRouter>(kinds, file.router_sections);
    file.params.num_clusters = kClusterSizes.size();
    file.params.mem_dim = mem_dim;
    file.params.routing = c.routing;
    file.params.num_inner_clusters = num_inner_clusters;
    file.params.data_pages = file.clusters.data_pages;
    file.params.build_id = kBuildId;
    file.companion.size = companion_bytes(file.clusters);
    file.companion.fingerprint =
        centers_fingerprint(file.rotated_centers.data(), file.rotated_centers.size());
    return file;
}

MainFile default_main_file() {
    return make_main_file({METRIC_L2, Routing::Flat, 9, std::nullopt, 32});
}

std::string params_bytes(const Params& params) {
    std::string bytes(kParamsBytes, '\0');
    encode_params(params, reinterpret_cast<uint8_t*>(bytes.data()));
    return bytes;
}

void replace_section(const std::string& path, uint32_t kind, const std::string& bytes) {
    rabitq_test::replace_format2_section(
        path, f2::IndexKind::IvfSsd, rabitq_test::kIvfSsdSections, kind, bytes
    );
}

std::string section(const std::string& path, uint32_t kind) {
    return rabitq_test::read_format2_section(
        path, f2::IndexKind::IvfSsd, rabitq_test::kIvfSsdSections, kind
    );
}

void write_file_bytes(const std::string& path, const std::vector<char>& bytes) {
    std::ofstream output(path, std::ios::binary | std::ios::trunc);
    output.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
}

// Encodings

TEST(IvfSsdPersistenceTest, ParamsAreFortyEightLittleEndianBytes) {
    Params params;
    params.num_clusters = 0x0102030405060708ULL;
    params.mem_dim = 768;
    params.routing = Routing::IRQ;
    params.num_inner_clusters = 10;
    params.data_pages = 0x1122334455667788ULL;
    params.build_id = 0xFEDCBA9876543210ULL;
    std::array<uint8_t, kParamsBytes> bytes{};
    bytes.fill(0xAB);
    encode_params(params, bytes.data());
    EXPECT_EQ(bytes[0], 0x08);
    EXPECT_EQ(bytes[7], 0x01);
    EXPECT_EQ(f2::get_u64(bytes.data()), params.num_clusters);
    EXPECT_EQ(f2::get_u64(bytes.data() + 8), 768U);
    EXPECT_EQ(f2::get_u32(bytes.data() + 16), 4U);
    EXPECT_EQ(f2::get_u32(bytes.data() + 20), 0U);
    EXPECT_EQ(f2::get_u64(bytes.data() + 24), 10U);
    EXPECT_EQ(f2::get_u64(bytes.data() + 32), params.data_pages);
    EXPECT_EQ(f2::get_u64(bytes.data() + 40), params.build_id);

    const Params decoded = decode_params(bytes.data());
    EXPECT_EQ(decoded.num_clusters, params.num_clusters);
    EXPECT_EQ(decoded.mem_dim, params.mem_dim);
    EXPECT_EQ(decoded.routing, Routing::IRQ);
    EXPECT_EQ(decoded.num_inner_clusters, params.num_inner_clusters);
    EXPECT_EQ(decoded.data_pages, params.data_pages);
    EXPECT_EQ(decoded.build_id, params.build_id);

    for (const Routing routing : {Routing::Flat, Routing::HNSW}) {
        params.routing = routing;
        encode_params(params, bytes.data());
        EXPECT_EQ(decode_params(bytes.data()).routing, routing);
    }
    for (const uint32_t routing : {0U, 2U, 5U}) {
        encode_params(params, bytes.data());
        f2::put_u32(bytes.data() + 16, routing);
        expect_error<FormatError>(
            [&] { static_cast<void>(decode_params(bytes.data())); },
            "IVF-SSD index file has unknown routing " + std::to_string(routing)
        );
    }
    encode_params(params, bytes.data());
    f2::put_u32(bytes.data() + 20, 1);
    expect_error<FormatError>(
        [&] { static_cast<void>(decode_params(bytes.data())); },
        "IVF-SSD index file parameters have a nonzero reserved field"
    );
}

TEST(IvfSsdPersistenceTest, CompanionEntryHoldsItsFixedFields) {
    CompanionEntry entry;
    entry.size = 12288;
    entry.fingerprint = 0x0F1E2D3C4B5A6978ULL;
    std::array<uint8_t, kCompanionEntryBytes> bytes{};
    bytes.fill(0xCD);
    encode_companion_entry(entry, bytes.data());
    EXPECT_EQ(f2::get_u32(bytes.data()), 1U);
    EXPECT_EQ(f2::get_u32(bytes.data() + 4), 0U);
    EXPECT_EQ(std::string(reinterpret_cast<const char*>(bytes.data() + 8), 4), ".ssd");
    for (size_t i = 12; i < 40; ++i) {
        EXPECT_EQ(bytes[i], 0) << i;
    }
    EXPECT_EQ(f2::get_u64(bytes.data() + 40), entry.size);
    EXPECT_EQ(f2::get_u64(bytes.data() + 48), entry.fingerprint);
    const CompanionEntry decoded = decode_companion_entry(bytes.data());
    EXPECT_EQ(decoded.size, entry.size);
    EXPECT_EQ(decoded.fingerprint, entry.fingerprint);

    // Role, reserved field and suffix are fixed.
    for (const size_t offset : {size_t{0}, size_t{4}, size_t{11}, size_t{12}, size_t{39}}) {
        std::array<uint8_t, kCompanionEntryBytes> damaged = bytes;
        damaged[offset] ^= 0x40;
        expect_error<FormatError>(
            [&] { static_cast<void>(decode_companion_entry(damaged.data())); },
            "IVF-SSD index file has an invalid companion entry"
        );
    }
}

HeaderPage distinct_header_page() {
    HeaderPage header;
    header.fingerprint = 0x1111111111111111ULL;
    header.build_id = 0x2222222222222222ULL;
    header.num_points = 3;
    header.code_bits = 4;
    header.raw_type = 5;
    header.num_clusters = 6;
    header.dim = 7;
    header.padded_dim = 8;
    header.mem_dim = 9;
    header.record_bytes = 10;
    header.records_per_read = 11;
    header.pages_per_read = 12;
    header.data_pages = 13;
    header.metric = 14;
    return header;
}

TEST(IvfSsdPersistenceTest, HeaderPageHoldsItsFixedFields) {
    const HeaderPage header = distinct_header_page();
    PageBuffer page(kPageBytes, 0xEE);
    encode_header_page(header, page.data());
    EXPECT_EQ(std::memcmp(page.data(), "RABQSSD\0", 8), 0);
    EXPECT_EQ(f2::get_u32(page.data() + 8), 1U);
    EXPECT_EQ(f2::get_u32(page.data() + 12), 4096U);
    EXPECT_EQ(f2::get_u64(page.data() + 16), header.fingerprint);
    EXPECT_EQ(f2::get_u64(page.data() + 24), header.build_id);
    EXPECT_EQ(f2::get_u64(page.data() + 32), 3U);
    EXPECT_EQ(f2::get_u32(page.data() + 40), 4U);
    EXPECT_EQ(f2::get_u32(page.data() + 44), 5U);
    EXPECT_EQ(f2::get_u64(page.data() + 48), 6U);
    EXPECT_EQ(f2::get_u64(page.data() + 56), 7U);
    EXPECT_EQ(f2::get_u64(page.data() + 64), 8U);
    EXPECT_EQ(f2::get_u64(page.data() + 72), 9U);
    EXPECT_EQ(f2::get_u64(page.data() + 80), 10U);
    EXPECT_EQ(f2::get_u64(page.data() + 88), 11U);
    EXPECT_EQ(f2::get_u64(page.data() + 96), 12U);
    EXPECT_EQ(f2::get_u64(page.data() + 104), 13U);
    EXPECT_EQ(f2::get_u32(page.data() + 112), 14U);
    EXPECT_EQ(f2::get_u32(page.data() + 116), 0U);
    for (size_t i = 120; i < kPageBytes - 4; ++i) {
        ASSERT_EQ(page[i], 0) << i;
    }
    EXPECT_EQ(f2::get_u32(page.data() + kPageBytes - 4), header_page_crc(page.data()));
}

TEST(IvfSsdPersistenceTest, FingerprintIsFnv1aOfTheCenterBytes) {
    std::mt19937 rng(11);
    std::normal_distribution<float> normal;
    std::vector<float> centers(3 * kPaddedDim);
    for (float& value : centers) {
        value = normal(rng);
    }
    // Use the FNV-1a constants specified in docs/formats.md.
    uint64_t expected = 1469598103934665603ULL;
    const auto* bytes = reinterpret_cast<const unsigned char*>(centers.data());
    for (size_t i = 0; i < centers.size() * sizeof(float); ++i) {
        expected ^= bytes[i];
        expected *= 1099511628211ULL;
    }
    EXPECT_EQ(centers_fingerprint(centers.data(), centers.size()), expected);
    EXPECT_EQ(centers_fingerprint(centers.data(), 0), 1469598103934665603ULL);
    centers[5] = std::nextafter(centers[5], 10.0F);
    EXPECT_NE(centers_fingerprint(centers.data(), centers.size()), expected);
}

TEST(IvfSsdPersistenceTest, HeaderPageDescribesTheLayout) {
    struct Case {
        size_t nbits;
        size_t mem_dim;
        std::optional<RawType> raw_type;
        uint32_t code_bits;
        uint32_t page_raw_type;
    };
    const std::vector<Case> cases = {
        {9, 64, std::nullopt, 9, 0},
        {32, 64, RawType::Float32, 1, 1},
        {32, kPaddedDim, RawType::Uint8, 1, 2},
    };
    for (const Case& c : cases) {
        for (const MetricType metric : {METRIC_L2, METRIC_IP}) {
            const Layout layout =
                make_layout(kDim, kPaddedDim, c.nbits, c.mem_dim, c.raw_type);
            const ClusterTable clusters =
                make_cluster_table(layout, kClusterSizes.data(), kClusterSizes.size());
            const HeaderPage header = make_header_page(layout, clusters, metric, 17, 19);
            EXPECT_EQ(header.fingerprint, 17U);
            EXPECT_EQ(header.build_id, 19U);
            EXPECT_EQ(header.num_points, kNumPoints);
            EXPECT_EQ(header.code_bits, c.code_bits);
            EXPECT_EQ(header.raw_type, c.page_raw_type);
            EXPECT_EQ(header.num_clusters, kClusterSizes.size());
            EXPECT_EQ(header.dim, kDim);
            EXPECT_EQ(header.padded_dim, kPaddedDim);
            EXPECT_EQ(header.mem_dim, c.mem_dim);
            EXPECT_EQ(header.record_bytes, layout.record_bytes);
            EXPECT_EQ(header.records_per_read, layout.records_per_read);
            EXPECT_EQ(header.pages_per_read, layout.pages_per_read);
            EXPECT_EQ(header.data_pages, clusters.data_pages);
            EXPECT_EQ(header.metric, metric == METRIC_L2 ? 1U : 2U);
        }
    }
}

// The main file

TEST(IvfSsdPersistenceTest, MainFileHoldsTheHeaderAndSectionsInKindOrder) {
    const std::vector<MainFileCase> cases = {
        {METRIC_L2, Routing::Flat, 9, std::nullopt, 32},
        {METRIC_IP, Routing::HNSW, 32, RawType::Float32, 64},
        {METRIC_L2, Routing::IRQ, 32, RawType::Uint8, 32},
    };
    for (const MainFileCase& c : cases) {
        SCOPED_TRACE("routing " + std::to_string(static_cast<uint32_t>(c.routing)));
        const MainFile file = make_main_file(c);
        const rabitq_test::TempFile temp("ivf-ssd-main-file");
        file.write(temp.path());
        rabitq_test::Format2Contents contents = rabitq_test::read_format2_file(
            temp.path(), f2::IndexKind::IvfSsd, rabitq_test::kIvfSsdSections
        );

        const f2::Header& header = contents.header;
        EXPECT_EQ(header.index_kind, f2::IndexKind::IvfSsd);
        EXPECT_EQ(
            header.metric, c.metric == METRIC_L2 ? f2::Metric::L2 : f2::Metric::InnerProduct
        );
        EXPECT_EQ(header.dim, kDim);
        EXPECT_EQ(header.padded_dim, kPaddedDim);
        EXPECT_EQ(header.code_bits, c.raw_type.has_value() ? 1U : c.nbits);
        const auto raw_type = !c.raw_type.has_value()           ? f2::RawType::None
                              : *c.raw_type == RawType::Float32 ? f2::RawType::Float32
                                                                : f2::RawType::Uint8;
        EXPECT_EQ(header.raw_type, raw_type);
        EXPECT_EQ(header.id_bits, c.id_bits);
        EXPECT_EQ(header.seed, std::optional<uint64_t>(kSeed));
        EXPECT_EQ(header.num_points, kNumPoints);
        EXPECT_EQ(contents.writer_version, RABITQ_TEST_LIBRARY_VERSION);

        std::vector<uint32_t> kinds = {1, 2, 1024, 1025, 1026};
        if (c.routing == Routing::HNSW) {
            kinds.push_back(1027);
        } else if (c.routing == Routing::IRQ) {
            kinds.push_back(1028);
            kinds.push_back(1029);
        }
        kinds.push_back(1030);
        kinds.push_back(1031);
        ASSERT_EQ(contents.sections.size(), kinds.size());
        for (size_t i = 0; i < kinds.size(); ++i) {
            const f2::Section& entry = contents.sections[i].first;
            EXPECT_EQ(entry.kind, kinds[i]);
            const bool checksummed = entry.kind == 2 || entry.kind == 1024 ||
                                     entry.kind == 1025 || entry.kind == 1028;
            EXPECT_EQ(
                entry.flags,
                f2::kSectionRequired | (checksummed ? f2::kSectionChecksummed : 0U)
            ) << entry.kind;
        }

        // Rotator blob: the index's rotation, dimensions and seed.
        const std::string& blob = contents.bytes(1);
        const rabitqlib::detail::DecodedRotator rotator =
            rabitqlib::detail::decode_rotator_blob(
                reinterpret_cast<const uint8_t*>(blob.data()), blob.size()
            );
        EXPECT_EQ(rotator.rotator->type(), RotatorType::FhtBlockRotator);
        EXPECT_EQ(rotator.rotator->dim(), kDim);
        EXPECT_EQ(rotator.rotator->padded_dim(), kPaddedDim);
        EXPECT_EQ(rotator.seed, std::optional<uint32_t>(kSeed));
        std::vector<float> input(kDim);
        for (size_t d = 0; d < kDim; ++d) {
            input[d] = static_cast<float>(d) - 40.0F;
        }
        std::vector<float> expected(kPaddedDim);
        std::vector<float> actual(kPaddedDim);
        file.rotator->rotate(input.data(), expected.data());
        rotator.rotator->rotate(input.data(), actual.data());
        EXPECT_EQ(actual, expected);

        const auto* entry = reinterpret_cast<const uint8_t*>(contents.bytes(2).data());
        EXPECT_EQ(decode_companion_entry(entry).size, file.companion.size);
        EXPECT_EQ(decode_companion_entry(entry).fingerprint, file.companion.fingerprint);
        EXPECT_EQ(contents.bytes(1024), params_bytes(file.params));
        const std::string& sizes = contents.bytes(1025);
        ASSERT_EQ(sizes.size(), 8 * kClusterSizes.size());
        for (size_t i = 0; i < kClusterSizes.size(); ++i) {
            EXPECT_EQ(
                f2::get_u64(reinterpret_cast<const uint8_t*>(sizes.data()) + (8 * i)),
                kClusterSizes[i]
            );
        }
        EXPECT_EQ(
            contents.bytes(1026),
            std::string(
                reinterpret_cast<const char*>(file.rotated_centers.data()),
                file.rotated_centers.size() * sizeof(float)
            )
        );
        if (c.routing == Routing::HNSW) {
            EXPECT_EQ(contents.bytes(1027), file.router_sections[0]);
        } else if (c.routing == Routing::IRQ) {
            EXPECT_EQ(contents.bytes(1028), file.router_sections[0]);
            EXPECT_EQ(contents.bytes(1029), file.router_sections[1]);
        }
        EXPECT_EQ(contents.bytes(1030), std::string(file.codes.data(), file.codes.size()));
        const std::string& ids = contents.bytes(1031);
        ASSERT_EQ(ids.size(), kNumPoints * (c.id_bits / 8));
        for (size_t i = 0; i < kNumPoints; ++i) {
            const auto* id =
                reinterpret_cast<const uint8_t*>(ids.data()) + (i * c.id_bits / 8);
            EXPECT_EQ(
                c.id_bits == 32 ? f2::get_u32(id) : f2::get_u64(id), (i * 7) % kNumPoints
            );
        }
    }
}

TEST(IvfSsdPersistenceTest, FileThatCannotBeOpenedThrowsRuntimeError) {
    const rabitq_test::TempFile temp("ivf-ssd-missing");
    expect_error<std::runtime_error>(
        [&] { static_cast<void>(IvfSsdIndex::load(temp.path().c_str())); },
        "IVF-SSD cannot open index file: " + temp.path()
    );
}

TEST(IvfSsdPersistenceTest, CosineMetricIsRejected) {
    const rabitq_test::TempFile temp("ivf-ssd-cosine");
    default_main_file().write(temp.path());
    rabitq_test::patch_format2_header(temp.path(), 44, 3, 4);
    expect_load_error(
        temp.path(),
        "IVF-SSD index file has the cosine metric; IVF-SSD supports L2 and inner product"
    );
}

TEST(IvfSsdPersistenceTest, HeaderRulesAreChecked) {
    const MainFile codes = default_main_file();
    const MainFile raw = make_main_file({METRIC_L2, Routing::Flat, 32, RawType::Uint8, 32});
    struct Patch {
        const MainFile* file;
        size_t offset;
        uint64_t value;
        size_t size;
        std::string message;
    };
    const std::vector<Patch> patches = {
        {&codes, 48, 63, 8, "IVF-SSD index file has dimension 63; at least 64 is required"},
        {&codes,
         56,
         160,
         8,
         "IVF-SSD index file has padded dimension 160, which is not a multiple of 64"},
        {&codes,
         64,
         0,
         4,
         "IVF-SSD index file has 0 code bits, which its raw type does not allow"},
        {&codes,
         64,
         1,
         4,
         "IVF-SSD index file has 1 code bits, which its raw type does not allow"},
        {&raw,
         64,
         2,
         4,
         "IVF-SSD index file has 2 code bits, which its raw type does not allow"},
        {&codes, 88, 0, 8, "IVF-SSD index file has no points"},
        {&codes,
         88,
         (uint64_t{1} << 32) + 1,
         8,
         "IVF-SSD index file has 32-bit IDs for 4294967297 points"},
        {&codes, 76, 0, 4, "IVF-SSD index file has a seed without the seed_known flag"},
        {&codes, 80, uint64_t{1} << 32, 8, "IVF-SSD index file has a seed above 32 bits"},
    };
    for (const Patch& patch : patches) {
        const rabitq_test::TempFile temp("ivf-ssd-header-rule");
        patch.file->write(temp.path());
        rabitq_test::patch_format2_header(
            temp.path(), patch.offset, patch.value, patch.size
        );
        expect_load_error(temp.path(), patch.message);
    }
    // A file without a seed.
    const rabitq_test::TempFile temp("ivf-ssd-no-seed");
    codes.write(temp.path());
    rabitq_test::patch_format2_header(temp.path(), 76, 0, 4);
    rabitq_test::patch_format2_header(temp.path(), 80, 0, 8);
    expect_load_error(temp.path(), "IVF-SSD index file has no seed");
}

TEST(IvfSsdPersistenceTest, ParametersAreChecked) {
    const MainFile flat = default_main_file();
    const MainFile irq = make_main_file({METRIC_IP, Routing::IRQ, 9, std::nullopt, 32});
    struct Change {
        const MainFile* file;
        void (*change)(Params&);
        std::string message;
    };
    const std::vector<Change> changes = {
        {&flat,
         [](Params& p) { p.num_clusters = 0; },
         "IVF-SSD index file has an invalid cluster count 0"},
        {&flat,
         [](Params& p) { p.num_clusters = (uint64_t{1} << 31) + 1; },
         "IVF-SSD index file has an invalid cluster count 2147483649"},
        {&flat,
         [](Params& p) { p.num_inner_clusters = 3; },
         "IVF-SSD index file has an invalid inner cluster count 3"},
        {&irq,
         [](Params& p) { p.num_inner_clusters = 0; },
         "IVF-SSD index file has an invalid inner cluster count 0"},
        {&irq,
         [](Params& p) { p.num_inner_clusters = 5; },
         "IVF-SSD index file has an invalid inner cluster count 5"},
        {&flat,
         [](Params& p) { p.num_clusters = 5; },
         "IVF-SSD index file section kind 1025 has 32 bytes; expected 40"},
        {&flat,
         [](Params& p) { p.mem_dim = 96; },
         "IVF-SSD index file has an invalid layout (IVF-SSD mem_dim must be a multiple of "
         "64 from 64 to the padded dimension)"},
        {&flat, [](Params& p) { ++p.data_pages; }, ""},
    };
    for (const Change& change : changes) {
        const rabitq_test::TempFile temp("ivf-ssd-params");
        change.file->write(temp.path());
        Params params = change.file->params;
        change.change(params);
        replace_section(temp.path(), kParamsSection, params_bytes(params));
        std::string message = change.message;
        if (message.empty()) {
            message = "IVF-SSD index file records " + std::to_string(params.data_pages) +
                      " data pages; its cluster sizes need " +
                      std::to_string(change.file->clusters.data_pages);
        }
        expect_load_error(temp.path(), message);
    }
    // Routing and the reserved field are checked by decode_params.
    const rabitq_test::TempFile temp("ivf-ssd-params-routing");
    flat.write(temp.path());
    std::string bytes = params_bytes(flat.params);
    f2::put_u32(reinterpret_cast<uint8_t*>(bytes.data()) + 16, 2);
    replace_section(temp.path(), kParamsSection, bytes);
    expect_load_error(temp.path(), "IVF-SSD index file has unknown routing 2");
}

std::string sizes_bytes(const std::vector<uint64_t>& sizes) {
    std::string bytes(8 * sizes.size(), '\0');
    for (size_t i = 0; i < sizes.size(); ++i) {
        f2::put_u64(reinterpret_cast<uint8_t*>(bytes.data()) + (8 * i), sizes[i]);
    }
    return bytes;
}

TEST(IvfSsdPersistenceTest, ClusterSizesMustSumToPointCount) {
    const MainFile file = default_main_file();
    const std::vector<std::pair<std::vector<uint64_t>, std::string>> cases = {
        {{3, 0, 40, 6},
         "IVF-SSD index file cluster sizes do not add up to its point count"},
        {{3, 0, 48, 7}, "IVF-SSD index file cluster sizes exceed its point count"},
        {{std::numeric_limits<uint64_t>::max(), 0, 0, 0},
         "IVF-SSD index file cluster sizes exceed its point count"},
    };
    for (const auto& [sizes, message] : cases) {
        const rabitq_test::TempFile temp("ivf-ssd-sizes");
        file.write(temp.path());
        replace_section(temp.path(), kClusterSizesSection, sizes_bytes(sizes));
        expect_load_error(temp.path(), message);
    }
}

TEST(IvfSsdPersistenceTest, ClusterSizesBeyondSixtyFourBitsAreRejected) {
    // 2^62 points in one cluster: the sizes add up, but the cluster's codes do not fit.
    constexpr uint64_t kHuge = uint64_t{1} << 62;
    const rabitq_test::TempFile temp("ivf-ssd-huge-cluster");
    make_main_file({METRIC_L2, Routing::Flat, 9, std::nullopt, 64}).write(temp.path());
    replace_section(temp.path(), kClusterSizesSection, sizes_bytes({kHuge, 0, 0, 0}));
    rabitq_test::patch_format2_header(temp.path(), 88, kHuge, 8);  // num_points
    expect_load_error(
        temp.path(),
        "IVF-SSD index file has cluster sizes beyond 64 bits (IVF-SSD size exceeds 64 bits)"
    );
}

TEST(IvfSsdPersistenceTest, SectionSizesAreChecked) {
    const MainFile file = default_main_file();
    for (const uint32_t kind : {2U, 1024U, 1026U, 1030U, 1031U}) {
        const rabitq_test::TempFile temp("ivf-ssd-section-size");
        file.write(temp.path());
        std::string bytes = section(temp.path(), kind);
        const size_t expected = bytes.size();
        bytes.pop_back();
        replace_section(temp.path(), kind, bytes);
        expect_load_error(
            temp.path(),
            "IVF-SSD index file section kind " + std::to_string(kind) + " has " +
                std::to_string(expected - 1) + " bytes; expected " +
                std::to_string(expected)
        );
    }
}

TEST(IvfSsdPersistenceTest, MissingSectionsAreRejected) {
    const MainFile hnsw = make_main_file({METRIC_L2, Routing::HNSW, 9, std::nullopt, 32});
    const MainFile irq = make_main_file({METRIC_L2, Routing::IRQ, 9, std::nullopt, 32});
    const std::vector<std::pair<const MainFile*, uint32_t>> cases = {
        {&hnsw, 1},
        {&hnsw, 2},
        {&hnsw, 1024},
        {&hnsw, 1025},
        {&hnsw, 1026},
        {&hnsw, 1027},
        {&hnsw, 1030},
        {&hnsw, 1031},
        {&irq, 1028},
        {&irq, 1029},
    };
    for (const auto& [file, kind] : cases) {
        const rabitq_test::TempFile temp("ivf-ssd-missing-section");
        file->write(temp.path());
        rabitq_test::Format2Contents contents = rabitq_test::read_format2_file(
            temp.path(), f2::IndexKind::IvfSsd, rabitq_test::kIvfSsdSections
        );
        contents.remove(kind);
        rabitq_test::write_format2_file(temp.path(), contents);
        expect_load_error(
            temp.path(), "IVF-SSD index file has no section kind " + std::to_string(kind)
        );
    }
}

TEST(IvfSsdPersistenceTest, RoutingSectionsMustBeThoseOfTheRouting) {
    const MainFile hnsw = make_main_file({METRIC_L2, Routing::HNSW, 9, std::nullopt, 32});
    const MainFile irq = make_main_file({METRIC_L2, Routing::IRQ, 9, std::nullopt, 32});
    const std::string foreign = "IVF-SSD index file has routing data of another routing";
    struct Case {
        const MainFile* file;
        Routing routing;
        std::string message;
    };
    const std::vector<Case> cases = {
        {&hnsw, Routing::Flat, foreign},
        {&hnsw, Routing::IRQ, foreign},
        {&irq, Routing::Flat, foreign},
        {&irq, Routing::HNSW, "IVF-SSD index file has no section kind 1027"},
    };
    for (const Case& c : cases) {
        const rabitq_test::TempFile temp("ivf-ssd-foreign-routing");
        c.file->write(temp.path());
        Params params = c.file->params;
        params.routing = c.routing;
        params.num_inner_clusters = c.routing == Routing::IRQ ? 2 : 0;
        replace_section(temp.path(), kParamsSection, params_bytes(params));
        expect_load_error(temp.path(), c.message);
    }
}

TEST(IvfSsdPersistenceTest, CompanionEntryMustMatchTheClusters) {
    const MainFile file = default_main_file();
    {
        const rabitq_test::TempFile temp("ivf-ssd-entry-size");
        file.write(temp.path());
        CompanionEntry entry = file.companion;
        entry.size += kPageBytes;
        std::string bytes(kCompanionEntryBytes, '\0');
        encode_companion_entry(entry, reinterpret_cast<uint8_t*>(bytes.data()));
        replace_section(temp.path(), f2::kCompanionsSection, bytes);
        expect_load_error(
            temp.path(),
            "IVF-SSD index file records a companion of " + std::to_string(entry.size) +
                " bytes; its cluster sizes need " + std::to_string(file.companion.size)
        );
    }
    const rabitq_test::TempFile temp("ivf-ssd-entry-role");
    file.write(temp.path());
    std::string bytes = section(temp.path(), f2::kCompanionsSection);
    bytes[0] = 2;
    replace_section(temp.path(), f2::kCompanionsSection, bytes);
    expect_load_error(temp.path(), "IVF-SSD index file has an invalid companion entry");
}

TEST(IvfSsdPersistenceTest, RotatorMustMatchTheHeader) {
    const MainFile file = default_main_file();
    {
        // The blob of a rotator of another dimension.
        const rabitq_test::TempFile temp("ivf-ssd-rotator-dim");
        file.write(temp.path());
        const std::unique_ptr<Rotator<float>> other(
            choose_rotator<float>(
                kPaddedDim, RotatorType::FhtBlockRotator, kPaddedDim, kSeed
            )
        );
        std::string blob(rabitqlib::detail::rotator_blob_bytes(*other), '\0');
        rabitqlib::detail::encode_rotator_blob(
            *other, kSeed, reinterpret_cast<uint8_t*>(blob.data())
        );
        replace_section(temp.path(), f2::kRotatorSection, blob);
        expect_load_error(
            temp.path(), "IVF-SSD index file rotator does not match its dimensions"
        );
    }
    {
        // The blob of a rotator of another type.
        const rabitq_test::TempFile temp("ivf-ssd-rotator-type");
        file.write(temp.path());
        const std::unique_ptr<Rotator<float>> matrix(
            choose_rotator<float>(kDim, RotatorType::MatrixRotator, kPaddedDim, kSeed)
        );
        std::string blob(rabitqlib::detail::rotator_blob_bytes(*matrix), '\0');
        rabitqlib::detail::encode_rotator_blob(
            *matrix, kSeed, reinterpret_cast<uint8_t*>(blob.data())
        );
        replace_section(temp.path(), f2::kRotatorSection, blob);
        expect_load_error(
            temp.path(), "IVF-SSD index file has a rotator other than FHT/block"
        );
    }
    const rabitq_test::TempFile temp("ivf-ssd-rotator-damaged");
    file.write(temp.path());
    std::string blob = section(temp.path(), f2::kRotatorSection);
    blob[blob.size() - 1] = static_cast<char>(blob[blob.size() - 1] ^ 0x10);
    replace_section(temp.path(), f2::kRotatorSection, blob);
    try {
        static_cast<void>(IvfSsdIndex::load(temp.path().c_str()));
        ADD_FAILURE() << "a damaged rotator blob was accepted";
    } catch (const FormatError& error) {
        EXPECT_EQ(
            std::string(error.what())
                .rfind("IVF-SSD index file has an invalid rotator (", 0),
            0U
        ) << error.what();
    }
}

// Saved indexes

std::vector<float> gaussian(size_t count, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> normal;
    std::vector<float> values(count);
    for (float& value : values) {
        value = normal(rng);
    }
    return values;
}

// Point i belongs to cluster i % num_clusters.
struct Dataset {
    size_t num_points = 0;
    size_t num_clusters = 0;
    std::vector<float> points;
    std::vector<uint8_t> bytes;  // the points rounded into [0, 255]
    std::vector<PID> cluster_ids;
    std::vector<float> means;  // of the float points of each cluster
    std::vector<float> byte_means;
};

Dataset make_dataset(size_t num_points, size_t num_clusters, uint32_t seed) {
    Dataset data;
    data.num_points = num_points;
    data.num_clusters = num_clusters;
    data.points = rabitq_test::clustered(num_points, kDim, num_clusters, seed);
    data.means = rabitq_test::cluster_means(data.points, kDim, num_clusters);
    std::vector<float> rounded;
    for (const float value : data.points) {
        rounded.push_back(
            std::min(255.0F, std::max(0.0F, std::round(128.0F + 20.0F * value)))
        );
        data.bytes.push_back(static_cast<uint8_t>(rounded.back()));
    }
    data.byte_means = rabitq_test::cluster_means(rounded, kDim, num_clusters);
    for (size_t i = 0; i < num_points; ++i) {
        data.cluster_ids.push_back(static_cast<PID>(i % num_clusters));
    }
    return data;
}

struct Store {
    size_t nbits;
    size_t mem_dim;
    bool bytes;  // uint8 points
};

Settings settings_for(
    MetricType metric, Routing routing, const Store& store, size_t num_clusters
) {
    Settings settings;
    settings.dim = kDim;
    settings.num_clusters = num_clusters;
    settings.metric = metric;
    settings.nbits = store.nbits;
    settings.routing = routing;
    settings.mem_dim = store.mem_dim;
    settings.seed = kSeed;
    return settings;
}

std::unique_ptr<IvfSsd> filled_engine(
    MetricType metric, Routing routing, const Store& store, const Dataset& data
) {
    auto engine =
        std::make_unique<IvfSsd>(settings_for(metric, routing, store, data.num_clusters));
    const float* means = store.bytes ? data.byte_means.data() : data.means.data();
    engine->set_centroids(means, 1, default_training_parameters(metric, kSeed));
    AddOptions options;
    options.cluster_ids = data.cluster_ids.data();
    options.num_threads = 2;
    if (store.bytes) {
        engine->add(data.bytes.data(), data.num_points, options);
    } else {
        engine->add(data.points.data(), data.num_points, options);
    }
    return engine;
}

TEST(IvfSsdPersistenceTest, RoundTripKeepsEveryArray) {
    RABITQ_SKIP_WITHOUT_DIRECT_IO();
    const Dataset data = make_dataset(300, 4, 31);
    const std::vector<Store> stores = {
        {9, 64, false}, {32, kPaddedDim, false}, {32, 64, true}};
    for (const MetricType metric : {METRIC_L2, METRIC_IP}) {
        for (const Store& store : stores) {
            for (const Routing routing : {Routing::Flat, Routing::HNSW, Routing::IRQ}) {
                SCOPED_TRACE(
                    "metric " + std::to_string(metric) + " nbits " +
                    std::to_string(store.nbits) + " routing " +
                    std::to_string(static_cast<uint32_t>(routing))
                );
                using Access = IvfSsdTestAccess;
                std::unique_ptr<IvfSsd> engine =
                    filled_engine(metric, routing, store, data);
                const FloatStorage rotated_centers = Access::rotated_centers(*engine);
                const std::vector<float> norms = Access::center_norms(*engine);
                const std::vector<float> sqr_norms = Access::center_sqr_norms(*engine);
                ASSERT_EQ(rotated_centers.size(), data.num_clusters * kPaddedDim);
                const rabitq_test::TempFile temp("ivf-ssd-round-trip");
                engine->save(temp.path(), 2);
                EXPECT_EQ(engine->phase(), Phase::Stored);
                EXPECT_TRUE(Access::centers(*engine).empty());
                EXPECT_TRUE(Access::rotated_centers(*engine).empty());
                EXPECT_EQ(Access::center_norms(*engine), norms);
                EXPECT_EQ(Access::center_sqr_norms(*engine), sqr_norms);

                const std::unique_ptr<IvfSsd> loaded = IvfSsd::load(temp.path(), {});
                EXPECT_EQ(loaded->phase(), Phase::Stored);
                EXPECT_EQ(loaded->dim(), kDim);
                EXPECT_EQ(Access::layout(*loaded).padded_dim, kPaddedDim);
                EXPECT_EQ(loaded->num_clusters(), data.num_clusters);
                EXPECT_EQ(loaded->nbits(), store.nbits);
                EXPECT_EQ(loaded->metric(), metric);
                EXPECT_EQ(loaded->routing(), routing);
                EXPECT_EQ(loaded->mem_dim(), store.mem_dim);
                EXPECT_EQ(loaded->num_inner_clusters(), engine->num_inner_clusters());
                EXPECT_EQ(loaded->seed(), kSeed);
                EXPECT_EQ(loaded->num_points(), data.num_points);
                EXPECT_EQ(loaded->num_stored_points(), data.num_points);
                EXPECT_TRUE(loaded->is_trained());

                EXPECT_TRUE(Access::centers(*loaded).empty());
                EXPECT_TRUE(Access::rotated_centers(*loaded).empty());
                EXPECT_EQ(Access::center_norms(*loaded), norms);
                EXPECT_EQ(Access::center_sqr_norms(*loaded), sqr_norms);
                EXPECT_EQ(metric == METRIC_IP, !norms.empty());
                EXPECT_TRUE(Access::codes(*loaded) == Access::codes(*engine));
                EXPECT_EQ(Access::ids(*loaded).bits(), 32U);
                EXPECT_EQ(Access::ids(*loaded).size(), data.num_points);
                for (size_t i = 0; i < data.num_points; ++i) {
                    ASSERT_EQ(Access::ids(*loaded).get(i), Access::ids(*engine).get(i));
                }
                EXPECT_EQ(Access::clusters(*loaded).sizes, Access::clusters(*engine).sizes);
                EXPECT_EQ(
                    Access::layout(*loaded).record_bytes,
                    Access::layout(*engine).record_bytes
                );

                // Section 1026 holds the rotated encoding centers bit for bit.
                EXPECT_EQ(
                    section(temp.path(), kCentroidsSection),
                    std::string(
                        reinterpret_cast<const char*>(rotated_centers.data()),
                        rotated_centers.size() * sizeof(float)
                    )
                );
            }
        }
    }
}

struct Results {
    std::vector<Id> ids;
    std::vector<float> distances;
};

using Access = IvfSsdTestAccess;

// Requesting every point prevents pruning regardless of I/O completion order.
Results search_every_point(const IvfSsd& engine, const std::vector<float>& queries) {
    const size_t num_queries = queries.size() / kDim;
    const size_t k = engine.num_points();
    Results results{std::vector<Id>(num_queries * k), std::vector<float>(num_queries * k)};
    IvfSsdSearchOptions options;
    options.nprobe = engine.num_clusters();
    options.drain_alpha = 1.0F;
    options.num_threads = 2;
    std::vector<IvfSsdSearchStats> stats(num_queries);
    engine.search(
        queries.data(),
        num_queries,
        k,
        results.ids.data(),
        results.distances.data(),
        options,
        stats.data()
    );
    for (const IvfSsdSearchStats& query_stats : stats) {
        EXPECT_EQ(query_stats.points_scanned, k);
        EXPECT_EQ(query_stats.points_reranked, k);
    }
    return results;
}

TEST(IvfSsdPersistenceTest, ForcedSixtyFourBitIdsSearchLikeThirtyTwoBitIds) {
    RABITQ_SKIP_WITHOUT_DIRECT_IO();
    const Dataset data = make_dataset(200, 3, 87);
    const std::vector<float> queries = gaussian(4 * kDim, 89);
    const std::vector<Store> stores = {
        {32, kPaddedDim, false}, {32, 64, true}, {9, 64, false}};
    for (const MetricType metric : {METRIC_L2, METRIC_IP}) {
        for (const Store& store : stores) {
            SCOPED_TRACE(
                "metric " + std::to_string(metric) + " nbits " + std::to_string(store.nbits)
            );
            const std::unique_ptr<IvfSsd> narrow =
                filled_engine(metric, Routing::Flat, store, data);
            const std::unique_ptr<IvfSsd> wide =
                filled_engine(metric, Routing::Flat, store, data);
            Access::force_id_bits(*wide, 64);
            const rabitq_test::TempFile narrow_file("ivf-ssd-narrow-ids");
            const rabitq_test::TempFile wide_file("ivf-ssd-wide-id-results");
            narrow->save(narrow_file.path(), 1);
            wide->save(wide_file.path(), 1);
            ASSERT_EQ(Access::ids(*narrow).bits(), 32U);
            ASSERT_EQ(Access::ids(*wide).bits(), 64U);
            const Results expected = search_every_point(*narrow, queries);
            const Results actual = search_every_point(*wide, queries);
            EXPECT_EQ(actual.ids, expected.ids);
            EXPECT_EQ(actual.distances, expected.distances);
            const std::unique_ptr<IvfSsd> loaded = IvfSsd::load(wide_file.path(), {});
            ASSERT_EQ(Access::ids(*loaded).bits(), 64U);
            const Results reloaded = search_every_point(*loaded, queries);
            EXPECT_EQ(reloaded.ids, expected.ids);
            EXPECT_EQ(reloaded.distances, expected.distances);
        }
    }
}

TEST(IvfSsdPersistenceTest, OffsetIdsAboveTwoToThe32SurviveSearch) {
    RABITQ_SKIP_WITHOUT_DIRECT_IO();
    constexpr uint64_t kOffset = uint64_t{1} << 40;
    const Dataset data = make_dataset(150, 3, 93);
    const std::vector<float> queries = gaussian(3 * kDim, 95);
    for (const Store& store : {Store{32, kPaddedDim, false}, Store{9, 64, false}}) {
        SCOPED_TRACE("nbits " + std::to_string(store.nbits));
        const rabitq_test::TempFile temp("ivf-ssd-offset-ids");
        filled_engine(METRIC_L2, Routing::IRQ, store, data)->save(temp.path(), 1);
        const std::unique_ptr<IvfSsd> loaded = IvfSsd::load(temp.path(), {});
        const Results before = search_every_point(*loaded, queries);
        Access::offset_ids(*loaded, kOffset);
        ASSERT_EQ(Access::ids(*loaded).bits(), 64U);
        const Results after = search_every_point(*loaded, queries);
        ASSERT_EQ(after.ids.size(), before.ids.size());
        for (size_t i = 0; i < before.ids.size(); ++i) {
            ASSERT_GE(before.ids[i], 0);
            EXPECT_EQ(after.ids[i], before.ids[i] + static_cast<Id>(kOffset));
        }
        EXPECT_EQ(after.distances, before.distances);
    }
}

TEST(IvfSsdPersistenceTest, SaveOpensTheCompanionWithDirectIo) {
    RABITQ_SKIP_WITHOUT_DIRECT_IO();
    const Dataset data = make_dataset(100, 2, 97);
    const std::unique_ptr<IvfSsd> engine =
        filled_engine(METRIC_L2, Routing::Flat, {9, 64, false}, data);
    EXPECT_EQ(Access::file(*engine), nullptr);
    const rabitq_test::TempFile temp("ivf-ssd-direct-io");
    engine->save(temp.path(), 1);
    const std::unique_ptr<IvfSsd> loaded = IvfSsd::load(temp.path(), {});
    struct stat companion{};
    ASSERT_EQ(::stat((temp.path() + ".ssd").c_str(), &companion), 0);
    for (const IvfSsd* stored : {engine.get(), loaded.get()}) {
        const DirectFile* file = Access::file(*stored);
        ASSERT_NE(file, nullptr);
        const int flags = ::fcntl(file->fd(), F_GETFL);
        ASSERT_GE(flags, 0);
        EXPECT_NE(flags & O_DIRECT, 0);
        EXPECT_EQ(flags & O_ACCMODE, O_RDONLY);
        // The open companion descriptor must survive the rename.
        struct stat opened{};
        ASSERT_EQ(::fstat(file->fd(), &opened), 0);
        EXPECT_EQ(opened.st_dev, companion.st_dev);
        EXPECT_EQ(opened.st_ino, companion.st_ino);
        EXPECT_EQ(file->size(), static_cast<uint64_t>(companion.st_size));
    }
}

void save_index(const Dataset& data, Routing routing, const std::string& path) {
    filled_engine(METRIC_L2, routing, {9, 64, false}, data)->save(path, 1);
}

TEST(IvfSsdPersistenceTest, MissingCompanionThrowsRuntimeError) {
    RABITQ_SKIP_WITHOUT_DIRECT_IO();
    const rabitq_test::TempFile temp("ivf-ssd-no-companion");
    save_index(make_dataset(100, 2, 61), Routing::Flat, temp.path());
    std::filesystem::remove(temp.path() + ".ssd");
    expect_error<std::runtime_error>(
        [&] { static_cast<void>(IvfSsdIndex::load(temp.path().c_str())); },
        "IVF-SSD cannot open " + temp.path() + ".ssd: No such file or directory"
    );
}

TEST(IvfSsdPersistenceTest, CompanionSizeMismatchThrowsFormatError) {
    RABITQ_SKIP_WITHOUT_DIRECT_IO();
    const rabitq_test::TempFile temp("ivf-ssd-size-mismatch");
    save_index(make_dataset(100, 2, 63), Routing::Flat, temp.path());
    const std::string companion = temp.path() + ".ssd";
    const auto size = std::filesystem::file_size(companion);
    for (const auto actual : {size + kPageBytes, size - kPageBytes}) {
        SCOPED_TRACE(actual);
        std::filesystem::resize_file(companion, actual);
        expect_load_error(
            temp.path(),
            "IVF-SSD companion " + companion + " has " + std::to_string(actual) +
                " bytes; its index file records " + std::to_string(size)
        );
    }
}

TEST(IvfSsdPersistenceTest, DamagedHeaderPageThrowsFormatError) {
    RABITQ_SKIP_WITHOUT_DIRECT_IO();
    const rabitq_test::TempFile temp("ivf-ssd-damaged-page");
    save_index(make_dataset(100, 2, 65), Routing::Flat, temp.path());
    const std::string companion = temp.path() + ".ssd";
    std::vector<char> bytes = file_bytes(companion);
    bytes[40] = static_cast<char>(bytes[40] ^ 0x01);
    write_file_bytes(companion, bytes);
    expect_load_error(temp.path(), "IVF-SSD companion does not belong to this index file");
}

TEST(IvfSsdPersistenceTest, CompanionOfAnotherBuildIsRejected) {
    RABITQ_SKIP_WITHOUT_DIRECT_IO();
    // Changing only the points preserves the center fingerprint but changes the build ID.
    const Dataset data = make_dataset(120, 3, 71);
    Dataset other = data;
    for (float& value : other.points) {
        value += 0.25F;
    }
    other.means = data.means;
    const rabitq_test::TempFile first("ivf-ssd-build-a");
    const rabitq_test::TempFile second("ivf-ssd-build-b");
    save_index(data, Routing::Flat, first.path());
    save_index(other, Routing::Flat, second.path());
    ASSERT_EQ(
        std::filesystem::file_size(first.path() + ".ssd"),
        std::filesystem::file_size(second.path() + ".ssd")
    );
    write_file_bytes(first.path() + ".ssd", file_bytes(second.path() + ".ssd"));
    expect_load_error(first.path(), "IVF-SSD companion does not belong to this index file");
}

TEST(IvfSsdPersistenceTest, DamagedCentersAreRejected) {
    RABITQ_SKIP_WITHOUT_DIRECT_IO();
    const rabitq_test::TempFile temp("ivf-ssd-damaged-centers");
    save_index(make_dataset(100, 2, 73), Routing::Flat, temp.path());
    std::string centers = section(temp.path(), kCentroidsSection);
    float value = 0;
    std::memcpy(&value, centers.data() + 4, sizeof(value));
    value = std::nextafter(value, 100.0F);
    std::memcpy(centers.data() + 4, &value, sizeof(value));
    replace_section(temp.path(), kCentroidsSection, centers);
    expect_load_error(
        temp.path(),
        "IVF-SSD index file centroids do not match the fingerprint of its companion"
    );
}

TEST(IvfSsdPersistenceTest, OutOfRangeIdIsRejected) {
    RABITQ_SKIP_WITHOUT_DIRECT_IO();
    const Dataset data = make_dataset(100, 2, 75);
    for (const unsigned id_bits : {32U, 64U}) {
        SCOPED_TRACE("id_bits " + std::to_string(id_bits));
        const rabitq_test::TempFile temp("ivf-ssd-bad-id");
        const std::unique_ptr<IvfSsd> engine =
            filled_engine(METRIC_L2, Routing::Flat, {9, 64, false}, data);
        if (id_bits == 64) {
            Access::force_id_bits(*engine, 64);
        }
        engine->save(temp.path(), 1);
        std::string ids = section(temp.path(), kIdsSection);
        auto* fourth = reinterpret_cast<uint8_t*>(ids.data()) + (3 * (id_bits / 8));
        if (id_bits == 32) {
            f2::put_u32(fourth, 100);
        } else {
            f2::put_u64(fourth, uint64_t{1} << 32);  // its low 32 bits alone are a valid ID
        }
        replace_section(temp.path(), kIdsSection, ids);
        expect_load_error(temp.path(), "IVF-SSD index file has a point ID out of range");
    }
}

TEST(IvfSsdPersistenceTest, UnknownOptionalSectionIsSkipped) {
    RABITQ_SKIP_WITHOUT_DIRECT_IO();
    const rabitq_test::TempFile temp("ivf-ssd-unknown-optional");
    save_index(make_dataset(100, 2, 77), Routing::HNSW, temp.path());
    rabitq_test::Format2Contents contents = rabitq_test::read_format2_file(
        temp.path(), f2::IndexKind::IvfSsd, rabitq_test::kIvfSsdSections
    );
    f2::Section unknown;
    unknown.kind = 1100;
    contents.sections.emplace_back(unknown, std::string(16, 'x'));
    rabitq_test::write_format2_file(temp.path(), contents);
    const IvfSsdIndex index = IvfSsdIndex::load(temp.path().c_str());
    EXPECT_EQ(index.num_points(), 100U);
    EXPECT_EQ(index.routing(), Routing::HNSW);
}

TEST(IvfSsdPersistenceTest, LoadOverrideBuildsRoutingInMemoryAndLeavesFilesUnchanged) {
    RABITQ_SKIP_WITHOUT_DIRECT_IO();
    const Dataset data = make_dataset(400, 5, 79);
    const std::vector<float> queries = gaussian(6 * kDim, 81);
    const Store store{2, kPaddedDim, false};
    const rabitq_test::TempFile irq("ivf-ssd-override-irq");
    const rabitq_test::TempFile flat("ivf-ssd-override-flat");
    filled_engine(METRIC_IP, Routing::IRQ, store, data)->save(irq.path(), 1);
    filled_engine(METRIC_IP, Routing::Flat, store, data)->save(flat.path(), 1);
    const std::vector<char> main_before = file_bytes(irq.path());
    const std::vector<char> companion_before = file_bytes(irq.path() + ".ssd");

    IvfSsdLoadOptions options;
    options.routing = Routing::Flat;
    options.num_threads = 2;
    const std::unique_ptr<IvfSsd> overridden = IvfSsd::load(irq.path(), options);
    EXPECT_EQ(overridden->routing(), Routing::Flat);
    EXPECT_EQ(overridden->num_inner_clusters(), 0U);
    EXPECT_EQ(file_bytes(irq.path()), main_before);
    EXPECT_EQ(file_bytes(irq.path() + ".ssd"), companion_before);
    const std::unique_ptr<IvfSsd> saved_flat = IvfSsd::load(flat.path(), {});
    const Results expected = search_every_point(*saved_flat, queries);
    const Results actual = search_every_point(*overridden, queries);
    EXPECT_EQ(actual.ids, expected.ids);
    EXPECT_EQ(actual.distances, expected.distances);

    // The stored routing again, and IRQ built in memory from a Flat file.
    options.routing = Routing::IRQ;
    EXPECT_EQ(IvfSsd::load(irq.path(), options)->num_inner_clusters(), 1U);
    const std::unique_ptr<IvfSsd> built_irq = IvfSsd::load(flat.path(), options);
    EXPECT_EQ(built_irq->routing(), Routing::IRQ);
    EXPECT_EQ(built_irq->num_inner_clusters(), 1U);
    options.routing = Routing::HNSW;
    EXPECT_EQ(IvfSsd::load(flat.path(), options)->routing(), Routing::HNSW);
}

TEST(IvfSsdPersistenceTest, DamagedIrqSizesAreRejected) {
    RABITQ_SKIP_WITHOUT_DIRECT_IO();
    const rabitq_test::TempFile temp("ivf-ssd-damaged-irq");
    save_index(make_dataset(100, 2, 83), Routing::IRQ, temp.path());
    const rabitq_test::Format2Contents contents = rabitq_test::read_format2_file(
        temp.path(), f2::IndexKind::IvfSsd, rabitq_test::kIvfSsdSections
    );
    uint64_t offset = 0;
    for (const auto& [entry, bytes] : contents.sections) {
        if (entry.kind == kIrqSizesSection) {
            EXPECT_NE(entry.flags & f2::kSectionChecksummed, 0U);
            offset = entry.offset;
        }
    }
    ASSERT_NE(offset, 0U);
    std::vector<char> bytes = file_bytes(temp.path());
    bytes[offset + 8] = static_cast<char>(bytes[offset + 8] ^ 0x01);
    write_file_bytes(temp.path(), bytes);
    expect_load_error(
        temp.path(), "IVF-SSD index file section kind 1028 checksum mismatch (corrupt file)"
    );
}

}  // namespace
}  // namespace rabitqlib::ivf_ssd::detail
