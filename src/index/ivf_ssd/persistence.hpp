#pragma once

#include <cstddef>
#include <cstdint>
#include <iosfwd>
#include <memory>
#include <string>
#include <vector>

#include "aio.hpp"
#include "layout.hpp"
#include "rabitqlib/core/metric.hpp"
#include "rabitqlib/core/rotator.hpp"
#include "rabitqlib/index/ivf_ssd/types.hpp"
#include "rabitqlib/index/ivf_ssd_index.hpp"
#include "rabitqlib/utils/memory.hpp"
#include "routing.hpp"

// Format 2, index kind 4 (docs/formats.md). Validate sizes before allocation.
// Readers throw FormatError for invalid content and std::runtime_error on open failure.
namespace rabitqlib::ivf_ssd::detail {

// IVF-SSD sections in addition to the shared rotator and companion table.
inline constexpr uint32_t kParamsSection = 1024;
inline constexpr uint32_t kClusterSizesSection = 1025;
inline constexpr uint32_t kCentroidsSection = 1026;
inline constexpr uint32_t kHnswRoutingSection = 1027;
inline constexpr uint32_t kIrqSizesSection = 1028;
inline constexpr uint32_t kIrqRoutingSection = 1029;
inline constexpr uint32_t kCodesSection = 1030;
inline constexpr uint32_t kIdsSection = 1031;

inline constexpr size_t kParamsBytes = 48;
inline constexpr size_t kCompanionEntryBytes = 56;
inline constexpr uint32_t kCompanionRole = 1;
inline constexpr const char* kCompanionSuffix = ".ssd";

// A companion page in memory, aligned for O_DIRECT reads and writes.
using PageBuffer = std::vector<uint8_t, memory::AlignedAllocator<uint8_t, kPageBytes>>;

struct Params {
    uint64_t num_clusters = 0;
    uint64_t mem_dim = 0;
    Routing routing = Routing::IRQ;
    uint64_t num_inner_clusters = 0;
    uint64_t data_pages = 0;
    uint64_t build_id = 0;
};
void encode_params(const Params& params, uint8_t* out);
[[nodiscard]] Params decode_params(const uint8_t* in);

struct CompanionEntry {
    uint64_t size = 0;
    uint64_t fingerprint = 0;
};
void encode_companion_entry(const CompanionEntry& entry, uint8_t* out);
[[nodiscard]] CompanionEntry decode_companion_entry(const uint8_t* in);

// FNV-1a over the rotated centers. The build ID also covers the stored codes, IDs
// and companion data pages.
[[nodiscard]] uint64_t centers_fingerprint(const float* rotated_centers, size_t num_values);

struct HeaderPage {
    uint64_t fingerprint = 0;
    uint64_t build_id = 0;
    uint64_t num_points = 0;
    uint32_t code_bits = 0;
    uint32_t raw_type = 0;  // 0 codes, 1 float32, 2 uint8
    uint64_t num_clusters = 0;
    uint64_t dim = 0;
    uint64_t padded_dim = 0;
    uint64_t mem_dim = 0;
    uint64_t record_bytes = 0;
    uint64_t records_per_read = 0;
    uint64_t pages_per_read = 0;
    uint64_t data_pages = 0;
    uint32_t metric = 0;  // format2::Metric: 1 L2, 2 inner product
};
// Write kPageBytes, including the CRC.
void encode_header_page(const HeaderPage& header, uint8_t* page);

[[nodiscard]] HeaderPage make_header_page(
    const Layout& layout,
    const ClusterTable& clusters,
    MetricType metric,
    uint64_t fingerprint,
    uint64_t build_id
);

// Pointers remain valid for the duration of write_main_file.
struct MainFileContents {
    const Layout* layout = nullptr;
    const ClusterTable* clusters = nullptr;
    MetricType metric = METRIC_L2;
    uint32_t seed = 0;
    const Rotator<float>* rotator = nullptr;
    const float* rotated_centers = nullptr;
    const Router* router = nullptr;
    const char* codes = nullptr;
    const IdArray* ids = nullptr;
    Params params;
    CompanionEntry companion;
};

// Open the main file for write_main_file, creating it if needed and keeping any contents.
// Throws std::runtime_error on failure.
[[nodiscard]] std::ofstream open_main_file(const std::string& path);

// Replace the contents of the main file, which open_main_file opened at `path`, and close
// it. Throws std::runtime_error on failure.
void write_main_file(
    const std::string& path, std::ofstream& output, const MainFileContents& contents
);

struct LoadedIndex {
    MetricType metric = METRIC_L2;
    uint32_t seed = 0;
    Layout layout;
    ClusterTable clusters;
    std::unique_ptr<Rotator<float>> rotator;
    FloatStorage rotated_centers;  // num_clusters x padded_dim
    ByteStorage codes;
    IdArray ids;
    std::unique_ptr<DirectFile> file;  // the companion, open for search
    std::unique_ptr<Router> router;    // the stored routing, or options.routing
};

// Read both files. If the requested routing differs from the stored one, rebuild
// the router in memory from the stored centers.
[[nodiscard]] LoadedIndex read_index(
    const std::string& filename, const IvfSsdLoadOptions& options
);

}  // namespace rabitqlib::ivf_ssd::detail
