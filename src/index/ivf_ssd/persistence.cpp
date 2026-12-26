#include "persistence.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <ios>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "../../core/blob.hpp"
#include "../../core/crc32.hpp"
#include "../common/index_facade.hpp"
#include "../format/format2.hpp"
#include "irq.hpp"
#include "rabitqlib/core/types.hpp"
#include "rabitqlib/index/format_error.hpp"
#include "rabitqlib/index/training.hpp"
#include "rabitqlib/utils/path.hpp"

namespace rabitqlib::ivf_ssd::detail {
namespace {
namespace f2 = index_detail::format2;
using f2::get_u32;
using f2::get_u64;
using f2::put_u32;
using f2::put_u64;

constexpr std::array<char, 8> kHeaderPageMagic = {'R', 'A', 'B', 'Q', 'S', 'S', 'D', '\0'};
constexpr uint32_t kHeaderPageVersion = 1;
constexpr size_t kHeaderPageCrcOffset = kPageBytes - sizeof(uint32_t);
constexpr size_t kSuffixOffset = 8;
constexpr size_t kSuffixBytes = 32;
// The checksummed sections hold the values that size later allocations.
constexpr uint32_t kMetadataFlags = f2::kSectionRequired | f2::kSectionChecksummed;

f2::RawType header_raw_type(const std::optional<RawType>& raw_type) {
    if (!raw_type.has_value()) {
        return f2::RawType::None;
    }
    return *raw_type == RawType::Uint8 ? f2::RawType::Uint8 : f2::RawType::Float32;
}

void check_header(const f2::Header& header) {
    if (header.metric == f2::Metric::Cosine) {
        throw FormatError(
            "IVF-SSD index file has the cosine metric; IVF-SSD supports L2 and inner "
            "product"
        );
    }
    if (header.dim < 64) {
        throw FormatError(
            "IVF-SSD index file has dimension " + std::to_string(header.dim) +
            "; at least 64 is required"
        );
    }
    if (header.padded_dim % 64 != 0) {
        throw FormatError(
            "IVF-SSD index file has padded dimension " + std::to_string(header.padded_dim) +
            ", which is not a multiple of 64"
        );
    }
    if (header.raw_type == f2::RawType::None ? header.code_bits < 2
                                             : header.code_bits != 1) {
        throw FormatError(
            "IVF-SSD index file has " + std::to_string(header.code_bits) +
            " code bits, which its raw type does not allow"
        );
    }
    if (header.num_points == 0) {
        throw FormatError("IVF-SSD index file has no points");
    }
    if (header.id_bits == 32 && header.num_points > (uint64_t{1} << 32)) {
        throw FormatError(
            "IVF-SSD index file has 32-bit IDs for " + std::to_string(header.num_points) +
            " points"
        );
    }
    if (!header.seed.has_value()) {
        throw FormatError("IVF-SSD index file has no seed");
    }
    if (*header.seed > std::numeric_limits<uint32_t>::max()) {
        throw FormatError("IVF-SSD index file has a seed above 32 bits");
    }
}

[[noreturn]] void throw_content_error(
    const std::string& what, const std::exception& error
) {
    throw FormatError("IVF-SSD index file has " + what + " (" + error.what() + ")");
}

// Translate shared validation errors into FormatError for persisted data.
template <class Function>
auto checked_content(const std::string& what, Function&& function) -> decltype(function()) {
    try {
        return std::forward<Function>(function)();
    } catch (const std::invalid_argument& error) {
        throw_content_error(what, error);
    } catch (const std::length_error& error) { throw_content_error(what, error); }
}

// The caller provides a buffer large enough for the entire section.
void read_bulk(f2::Reader& reader, const f2::Section& section, void* out) {
    reader.open(section).read(out, static_cast<size_t>(section.size));
}

void check_routing_sections(const f2::Reader& reader, Routing routing) {
    const std::array<std::pair<uint32_t, Routing>, 3> owners = {{
        {kHnswRoutingSection, Routing::HNSW},
        {kIrqSizesSection, Routing::IRQ},
        {kIrqRoutingSection, Routing::IRQ},
    }};
    for (const auto& [kind, owner] : owners) {
        if (owner == routing) {
            static_cast<void>(reader.require(kind));
        } else if (reader.find(kind) != nullptr) {
            throw FormatError("IVF-SSD index file has routing data of another routing");
        }
    }
}

template <class IdT>
bool ids_below(const IdT* ids, size_t count, uint64_t limit) {
    return std::all_of(ids, ids + count, [limit](IdT id) {
        return static_cast<uint64_t>(id) < limit;
    });
}

void check_companion(
    const DirectFile& file,
    const std::string& path,
    const HeaderPage& expected,
    uint64_t size
) {
    if (file.size() != size) {
        throw FormatError(
            "IVF-SSD companion " + path + " has " + std::to_string(file.size()) +
            " bytes; its index file records " + std::to_string(size)
        );
    }
    PageBuffer page(kPageBytes);
    try {
        file.read_at(page.data(), kPageBytes, 0);
    } catch (const std::runtime_error& error) {
        throw FormatError(
            std::string("IVF-SSD companion header page cannot be read (") + error.what() +
            ")"
        );
    }
    PageBuffer expected_page(kPageBytes);
    encode_header_page(expected, expected_page.data());
    if (page != expected_page) {
        throw FormatError("IVF-SSD companion does not belong to this index file");
    }
}

}  // namespace

void encode_params(const Params& params, uint8_t* out) {
    std::memset(out, 0, kParamsBytes);
    put_u64(out, params.num_clusters);
    put_u64(out + 8, params.mem_dim);
    put_u32(out + 16, static_cast<uint32_t>(params.routing));
    put_u64(out + 24, params.num_inner_clusters);
    put_u64(out + 32, params.data_pages);
    put_u64(out + 40, params.build_id);
}

Params decode_params(const uint8_t* in) {
    const uint32_t routing = get_u32(in + 16);
    if (!valid_routing(static_cast<Routing>(routing))) {
        throw FormatError(
            "IVF-SSD index file has unknown routing " + std::to_string(routing)
        );
    }
    if (get_u32(in + 20) != 0) {
        throw FormatError("IVF-SSD index file parameters have a nonzero reserved field");
    }
    Params params;
    params.num_clusters = get_u64(in);
    params.mem_dim = get_u64(in + 8);
    params.routing = static_cast<Routing>(routing);
    params.num_inner_clusters = get_u64(in + 24);
    params.data_pages = get_u64(in + 32);
    params.build_id = get_u64(in + 40);
    return params;
}

void encode_companion_entry(const CompanionEntry& entry, uint8_t* out) {
    std::memset(out, 0, kCompanionEntryBytes);
    put_u32(out, kCompanionRole);
    std::memcpy(out + kSuffixOffset, kCompanionSuffix, std::strlen(kCompanionSuffix));
    put_u64(out + 40, entry.size);
    put_u64(out + 48, entry.fingerprint);
}

CompanionEntry decode_companion_entry(const uint8_t* in) {
    std::array<uint8_t, kSuffixBytes> suffix{};
    std::memcpy(suffix.data(), kCompanionSuffix, std::strlen(kCompanionSuffix));
    if (get_u32(in) != kCompanionRole || get_u32(in + 4) != 0 ||
        std::memcmp(in + kSuffixOffset, suffix.data(), suffix.size()) != 0) {
        throw FormatError("IVF-SSD index file has an invalid companion entry");
    }
    CompanionEntry entry;
    entry.size = get_u64(in + 40);
    entry.fingerprint = get_u64(in + 48);
    return entry;
}

uint64_t centers_fingerprint(const float* rotated_centers, size_t num_values) {
    return fnv1a(rotated_centers, num_values * sizeof(float));
}

void encode_header_page(const HeaderPage& header, uint8_t* page) {
    std::memset(page, 0, kPageBytes);
    std::memcpy(page, kHeaderPageMagic.data(), kHeaderPageMagic.size());
    put_u32(page + 8, kHeaderPageVersion);
    put_u32(page + 12, static_cast<uint32_t>(kPageBytes));
    put_u64(page + 16, header.fingerprint);
    put_u64(page + 24, header.build_id);
    put_u64(page + 32, header.num_points);
    put_u32(page + 40, header.code_bits);
    put_u32(page + 44, header.raw_type);
    put_u64(page + 48, header.num_clusters);
    put_u64(page + 56, header.dim);
    put_u64(page + 64, header.padded_dim);
    put_u64(page + 72, header.mem_dim);
    put_u64(page + 80, header.record_bytes);
    put_u64(page + 88, header.records_per_read);
    put_u64(page + 96, header.pages_per_read);
    put_u64(page + 104, header.data_pages);
    put_u32(page + 112, header.metric);
    // Over the whole page, whose CRC field is still zero.
    put_u32(page + kHeaderPageCrcOffset, rabitqlib::detail::crc32(page, kPageBytes));
}

HeaderPage make_header_page(
    const Layout& layout,
    const ClusterTable& clusters,
    MetricType metric,
    uint64_t fingerprint,
    uint64_t build_id
) {
    HeaderPage header;
    header.fingerprint = fingerprint;
    header.build_id = build_id;
    header.num_points = clusters.num_points;
    header.code_bits = layout.code_bits();
    header.raw_type = static_cast<uint32_t>(header_raw_type(layout.raw_type));
    header.num_clusters = clusters.num_clusters();
    header.dim = layout.dim;
    header.padded_dim = layout.padded_dim;
    header.mem_dim = layout.mem_dim;
    header.record_bytes = layout.record_bytes;
    header.records_per_read = layout.records_per_read;
    header.pages_per_read = layout.pages_per_read;
    header.data_pages = clusters.data_pages;
    header.metric = static_cast<uint32_t>(f2::header_metric(metric));
    return header;
}

std::ofstream open_main_file(const std::string& path) {
    std::ofstream output(io_impl::filesystem_path(path), std::ios::binary | std::ios::app);
    if (!output.is_open()) {
        throw std::runtime_error("IVF-SSD cannot open index file for writing: " + path);
    }
    output.exceptions(std::ios::failbit | std::ios::badbit);
    return output;
}

void write_main_file(
    const std::string& path, std::ofstream& output, const MainFileContents& contents
) {
    const Layout& layout = *contents.layout;
    const ClusterTable& clusters = *contents.clusters;
    const IdArray& ids = *contents.ids;
    const size_t num_clusters = clusters.num_clusters();

    f2::Header header;
    header.index_kind = f2::IndexKind::IvfSsd;
    header.metric = f2::header_metric(contents.metric);
    header.dim = layout.dim;
    header.padded_dim = layout.padded_dim;
    header.code_bits = layout.code_bits();
    header.raw_type = header_raw_type(layout.raw_type);
    header.id_bits = ids.bits();
    header.seed = contents.seed;
    header.num_points = clusters.num_points;

    std::vector<uint8_t> rotator(rabitqlib::detail::rotator_blob_bytes(*contents.rotator));
    rabitqlib::detail::encode_rotator_blob(
        *contents.rotator, contents.seed, rotator.data()
    );
    std::array<uint8_t, kCompanionEntryBytes> companion{};
    encode_companion_entry(contents.companion, companion.data());
    std::array<uint8_t, kParamsBytes> params{};
    encode_params(contents.params, params.data());
    std::vector<uint8_t> sizes(sizeof(uint64_t) * num_clusters);
    for (size_t i = 0; i < num_clusters; ++i) {
        put_u64(sizes.data() + (sizeof(uint64_t) * i), clusters.sizes[i]);
    }
    const uint64_t center_bytes =
        checked_mul(checked_mul(num_clusters, layout.padded_dim), sizeof(float));

    const auto bytes = [](const auto& buffer) {
        return
            [&buffer](f2::SectionSink& sink) { sink.write(buffer.data(), buffer.size()); };
    };
    std::vector<f2::SectionWrite> sections = {
        {f2::kRotatorSection, f2::kSectionRequired, rotator.size(), bytes(rotator)},
        {f2::kCompanionsSection, kMetadataFlags, companion.size(), bytes(companion)},
        {kParamsSection, kMetadataFlags, params.size(), bytes(params)},
        {kClusterSizesSection, kMetadataFlags, sizes.size(), bytes(sizes)},
        {kCentroidsSection,
         f2::kSectionRequired,
         center_bytes,
         [&contents, center_bytes](f2::SectionSink& sink) {
             sink.write(contents.rotated_centers, static_cast<size_t>(center_bytes));
         }},
    };
    for (f2::SectionWrite& section : contents.router->sections()) {
        sections.push_back(std::move(section));
    }
    sections.push_back(
        {kCodesSection,
         f2::kSectionRequired,
         clusters.code_bytes,
         [&contents, &clusters](f2::SectionSink& sink) {
             sink.write(contents.codes, static_cast<size_t>(clusters.code_bytes));
         }}
    );
    sections.push_back(
        {kIdsSection, f2::kSectionRequired, ids.bytes(), [&ids](f2::SectionSink& sink) {
             sink.write(ids.byte_data(), ids.bytes());
         }}
    );

    // Only a link leads to a file with contents. A new file may lack owner write
    // permission, which truncating by path needs.
    const std::filesystem::path file = io_impl::filesystem_path(path);
    if (std::filesystem::is_regular_file(file) && std::filesystem::file_size(file) != 0) {
        std::filesystem::resize_file(file, 0);
    }
    f2::write_file(output, header, sections, RABITQ_LIBRARY_VERSION);
    output.close();
}

LoadedIndex read_index(const std::string& filename, const IvfSsdLoadOptions& options) {
    std::ifstream input(io_impl::filesystem_path(filename), std::ios::binary);
    if (!input.is_open()) {
        throw std::runtime_error("IVF-SSD cannot open index file: " + filename);
    }
    const std::vector<uint32_t> known_kinds = {
        f2::kRotatorSection,
        f2::kCompanionsSection,
        kParamsSection,
        kClusterSizesSection,
        kCentroidsSection,
        kHnswRoutingSection,
        kIrqSizesSection,
        kIrqRoutingSection,
        kCodesSection,
        kIdsSection};
    f2::Reader reader(input, f2::IndexKind::IvfSsd, known_kinds, check_header);
    const f2::Header& header = reader.header();
    const uint64_t num_points = header.num_points;
    const auto dim = static_cast<size_t>(header.dim);
    const auto padded_dim = static_cast<size_t>(header.padded_dim);

    LoadedIndex loaded;
    loaded.metric = f2::metric_type(header.metric);
    loaded.seed = static_cast<uint32_t>(*header.seed);

    // These counts determine the sizes of subsequent allocations.
    const Params params =
        decode_params(reader.read_all(reader.require(kParamsSection, kParamsBytes)).data());
    if (params.num_clusters == 0 || params.num_clusters > kMaxClusters) {
        throw FormatError(
            "IVF-SSD index file has an invalid cluster count " +
            std::to_string(params.num_clusters)
        );
    }
    const auto num_clusters = static_cast<size_t>(params.num_clusters);
    const bool inner_count_valid =
        params.routing == Routing::IRQ
            ? params.num_inner_clusters != 0 && params.num_inner_clusters <= num_clusters
            : params.num_inner_clusters == 0;
    if (!inner_count_valid) {
        throw FormatError(
            "IVF-SSD index file has an invalid inner cluster count " +
            std::to_string(params.num_inner_clusters)
        );
    }
    const std::vector<uint8_t> size_bytes = reader.read_all(
        reader.require(kClusterSizesSection, sizeof(uint64_t) * num_clusters)
    );
    std::vector<uint64_t> sizes(num_clusters);
    uint64_t total = 0;
    for (size_t i = 0; i < num_clusters; ++i) {
        const uint64_t size = get_u64(size_bytes.data() + (sizeof(uint64_t) * i));
        if (size > num_points - total) {
            throw FormatError("IVF-SSD index file cluster sizes exceed its point count");
        }
        total += size;
        sizes[i] = size;
    }
    if (total != num_points) {
        throw FormatError(
            "IVF-SSD index file cluster sizes do not add up to its point count"
        );
    }

    const bool raw = header.raw_type != f2::RawType::None;
    std::optional<RawType> raw_type;
    if (raw) {
        raw_type =
            header.raw_type == f2::RawType::Uint8 ? RawType::Uint8 : RawType::Float32;
    }
    loaded.layout = checked_content("an invalid layout", [&] {
        return make_layout(
            dim,
            padded_dim,
            raw ? 32 : header.code_bits,
            static_cast<size_t>(params.mem_dim),
            raw_type
        );
    });
    loaded.clusters = checked_content("cluster sizes beyond 64 bits", [&] {
        return make_cluster_table(loaded.layout, sizes.data(), num_clusters);
    });
    if (loaded.clusters.data_pages != params.data_pages) {
        throw FormatError(
            "IVF-SSD index file records " + std::to_string(params.data_pages) +
            " data pages; its cluster sizes need " +
            std::to_string(loaded.clusters.data_pages)
        );
    }

    const CompanionEntry entry = decode_companion_entry(
        reader.read_all(reader.require(f2::kCompanionsSection, kCompanionEntryBytes)).data()
    );
    const uint64_t companion_size = companion_bytes(loaded.clusters);
    if (entry.size != companion_size) {
        throw FormatError(
            "IVF-SSD index file records a companion of " + std::to_string(entry.size) +
            " bytes; its cluster sizes need " + std::to_string(companion_size)
        );
    }
    loaded.rotator = reader.read_rotator_section().rotator;
    if (loaded.rotator->type() != RotatorType::FhtBlockRotator) {
        throw FormatError("IVF-SSD index file has a rotator other than FHT/block");
    }
    const f2::Section& centers_section = reader.require(
        kCentroidsSection, checked_mul(checked_mul(num_clusters, padded_dim), sizeof(float))
    );
    const f2::Section& codes_section =
        reader.require(kCodesSection, loaded.clusters.code_bytes);
    const unsigned id_bits = header.id_bits;
    const f2::Section& ids_section =
        reader.require(kIdsSection, checked_mul(num_points, id_bits / 8));
    check_routing_sections(reader, params.routing);

    // Check the companion size and header before allocating centers, codes and IDs.
    const std::string companion = filename + kCompanionSuffix;
    loaded.file = std::make_unique<DirectFile>(companion);
    check_companion(
        *loaded.file,
        companion,
        make_header_page(
            loaded.layout,
            loaded.clusters,
            loaded.metric,
            entry.fingerprint,
            params.build_id
        ),
        companion_size
    );

    FloatStorage centers(num_clusters * padded_dim);
    read_bulk(reader, centers_section, centers.data());
    if (centers_fingerprint(centers.data(), centers.size()) != entry.fingerprint) {
        throw FormatError(
            "IVF-SSD index file centroids do not match the fingerprint of its companion"
        );
    }

    loaded.codes.resize(static_cast<size_t>(loaded.clusters.code_bytes));
    read_bulk(reader, codes_section, loaded.codes.data());
    loaded.ids = IdArray(id_bits, static_cast<size_t>(num_points));
    read_bulk(reader, ids_section, loaded.ids.byte_data());
    const bool ids_valid =
        id_bits == 32
            ? ids_below(loaded.ids.data<uint32_t>(), loaded.ids.size(), num_points)
            : ids_below(loaded.ids.data<uint64_t>(), loaded.ids.size(), num_points);
    if (!ids_valid) {
        throw FormatError("IVF-SSD index file has a point ID out of range");
    }

    const Routing routing = options.routing.value_or(params.routing);
    std::vector<float> routing_vectors;  // not read by a stored IRQ router
    if (routing != params.routing || params.routing != Routing::IRQ) {
        routing_vectors = make_routing_vectors(
            centers.data(),
            num_clusters,
            padded_dim,
            loaded.metric,
            options.num_threads.value_or(0)
        );
    }
    if (routing == params.routing) {
        loaded.router = read_router(
            params.routing,
            loaded.metric,
            routing_vectors.data(),
            num_clusters,
            padded_dim,
            static_cast<size_t>(params.num_inner_clusters),
            reader,
            input
        );
    } else {
        loaded.router = checked_content("centroids that cannot be routed", [&] {
            std::optional<InnerClustering> inner;
            if (routing == Routing::IRQ) {
                inner = train_inner_clustering(
                    routing_vectors.data(),
                    num_clusters,
                    padded_dim,
                    default_num_inner_clusters(num_clusters),
                    loaded.metric,
                    index_facade::with_num_threads(
                        default_training_parameters(loaded.metric, loaded.seed),
                        options.num_threads.value_or(0)
                    )
                );
            }
            return build_router(
                routing,
                loaded.metric,
                routing_vectors.data(),
                num_clusters,
                padded_dim,
                inner.has_value() ? &*inner : nullptr,
                options.num_threads.value_or(0)
            );
        });
    }
    loaded.rotated_centers = std::move(centers);
    return loaded;
}

}  // namespace rabitqlib::ivf_ssd::detail
