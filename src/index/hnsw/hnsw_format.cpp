#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <ios>
#include <istream>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "../../core/blob.hpp"
#include "../common/search_buffer.hpp"
#include "../common/visited_pool.hpp"
#include "../format/file_replacement.hpp"
#include "../format/format2.hpp"
#include "hnsw.hpp"
#include "hnsw_dispatch.hpp"
#include "hnsw_quant.hpp"
#include "hnsw_search_layers.hpp"
#include "rabitqlib/core/encoder.hpp"
#include "rabitqlib/core/metric.hpp"
#include "rabitqlib/core/query.hpp"
#include "rabitqlib/core/rotator.hpp"
#include "rabitqlib/index/format_error.hpp"
#include "rabitqlib/index/types.hpp"
#include "rabitqlib/utils/memory.hpp"
#include "rabitqlib/utils/path.hpp"
#include "rabitqlib/utils/space.hpp"

namespace rabitqlib::hnsw {

namespace {
// Index format 2 sections of HNSW-RaBitQ (docs/formats.md, "Section kinds").
constexpr uint32_t kParamsSection = 512;
constexpr uint32_t kCentroidsSection = 513;
constexpr uint32_t kRecordsSection = 514;
constexpr uint32_t kLevelsSection = 515;
constexpr uint32_t kUpperLinksSection = 516;
constexpr size_t kParamsBytes = 72;
}  // namespace

void HierarchicalNSW::save(const char* filename) const {
    if (level0_record_bytes_ == 0) {
        throw std::logic_error("HNSW index must be initialized before save");
    }
    if (num_stored_points_ == 0) {
        throw std::logic_error("HNSW index has no points to save; add points first");
    }
    if (filename == nullptr || filename[0] == '\0') {
        throw std::invalid_argument("HNSW index filename must not be empty");
    }
    check_writable("save");
    index_detail::save_replacing(filename, [this, filename](const std::string& path) {
        std::ofstream output(io_impl::filesystem_path(path), std::ios::binary);
        if (!output.is_open()) {
            // path may be a temporary file, so name the requested one.
            throw std::runtime_error(
                std::string("HNSW cannot open index file for writing: ") + filename
            );
        }
        write_file(output);
    });
}

void HierarchicalNSW::write_file(std::ofstream& output) const {
    namespace f2 = index_detail::format2;
    output.exceptions(std::ios::failbit | std::ios::badbit);
    const size_t element_count = num_stored_points_;

    f2::Header header;
    header.index_kind = f2::IndexKind::Hnsw;
    header.metric = f2::header_metric(metric_type());
    header.dim = dim_;
    header.padded_dim = padded_dim_;
    header.code_bits = static_cast<uint32_t>(ex_bits_ + 1);
    header.id_bits = 32;
    header.seed = seed_;
    header.num_points = element_count;

    // The rotation was drawn from the low 32 bits of the seed.
    std::vector<uint8_t> rotator(rabitqlib::detail::rotator_blob_bytes(*rotator_));
    rabitqlib::detail::encode_rotator_blob(
        *rotator_,
        seed_.has_value() ? std::optional<uint32_t>(static_cast<uint32_t>(*seed_))
                          : std::nullopt,
        rotator.data()
    );
    std::array<uint8_t, kParamsBytes> params{};
    f2::put_u64(params.data(), max_elements_);
    f2::put_u64(params.data() + 8, num_clusters_);
    f2::put_u64(params.data() + 16, M_);
    f2::put_u64(params.data() + 24, upper_layer_max_degree_);
    f2::put_u64(params.data() + 32, base_layer_max_degree_);
    f2::put_u64(params.data() + 40, ef_construction_);
    uint64_t multiplier_bits = 0;
    std::memcpy(&multiplier_bits, &level_multiplier_, sizeof(multiplier_bits));
    f2::put_u64(params.data() + 48, multiplier_bits);
    f2::put_u32(
        params.data() + 56, static_cast<uint32_t>(static_cast<int32_t>(max_level_))
    );
    f2::put_u64(params.data() + 64, entry_point_id_);
    std::vector<uint8_t> levels(sizeof(uint32_t) * element_count);
    uint64_t upper_bytes = 0;
    for (size_t i = 0; i < element_count; ++i) {
        f2::put_u32(levels.data() + (sizeof(uint32_t) * i), element_levels_[i]);
        upper_bytes += uint64_t(element_levels_[i]) * upper_layer_links_bytes_;
    }

    const auto bytes = [](const auto& buffer) {
        return
            [&buffer](f2::SectionSink& sink) { sink.write(buffer.data(), buffer.size()); };
    };
    const std::vector<f2::SectionWrite> sections = {
        {f2::kRotatorSection, f2::kSectionRequired, rotator.size(), bytes(rotator)},
        {kParamsSection,
         f2::kSectionRequired | f2::kSectionChecksummed,
         params.size(),
         bytes(params)},
        {kCentroidsSection,
         f2::kSectionRequired,
         sizeof(float) * num_clusters_ * padded_dim_,
         [this](f2::SectionSink& sink) {
             sink.write(
                 centroids_memory_.get(), sizeof(float) * num_clusters_ * padded_dim_
             );
         }},
        {kRecordsSection,
         f2::kSectionRequired,
         element_count * level0_record_bytes_,
         [&](f2::SectionSink& sink) {
             sink.write(data_level0_memory_.get(), element_count * level0_record_bytes_);
         }},
        {kLevelsSection, f2::kSectionRequired, levels.size(), bytes(levels)},
        {kUpperLinksSection,
         f2::kSectionRequired,
         upper_bytes,
         [&](f2::SectionSink& sink) {
             for (size_t i = 0; i < element_count; ++i) {
                 if (element_levels_[i] > 0) {
                     sink.write(
                         link_lists_[i].get(),
                         static_cast<size_t>(element_levels_[i]) * upper_layer_links_bytes_
                     );
                 }
             }
         }},
    };
    f2::write_file(output, header, sections, RABITQ_LIBRARY_VERSION);
    output.close();
}

void HierarchicalNSW::load(const char* filename) {
    if (filename == nullptr || filename[0] == '\0') {
        throw std::invalid_argument("HNSW index filename must not be empty");
    }
    std::ifstream input(io_impl::filesystem_path(filename), std::ios::binary);
    if (!input.is_open()) {
        throw std::runtime_error(std::string("HNSW cannot open index file: ") + filename);
    }

    // Keep the current index intact until the complete file has been validated.
    HierarchicalNSW loaded;
    if (index_detail::format2::has_magic(input, index_detail::format2::IndexKind::Hnsw)) {
        loaded.read_format2(input);
    } else {
        loaded.read_legacy(input);
    }

    loaded.visited_set_pool_ = std::make_unique<VisitedSetPool>(1, loaded.max_elements_);
    loaded.raw_dist_func_ = (loaded.metric_.kernel() == METRIC_IP) ? dot_product_dis<float>
                                                                   : euclidean_sqr<float>;
    loaded.ip_func_ = select_excode_ipfunc(loaded.ex_bits_);
    loaded.query_config_ =
        quant::faster_config(loaded.padded_dim_, SplitSingleQuery<float>::kNumBits);

    *this = std::move(loaded);
}

void HierarchicalNSW::read_format2(std::istream& input) {
    namespace f2 = index_detail::format2;
    const std::vector<uint32_t> known_kinds = {
        f2::kRotatorSection,
        kParamsSection,
        kCentroidsSection,
        kRecordsSection,
        kLevelsSection,
        kUpperLinksSection};
    f2::Reader reader(
        input, f2::IndexKind::Hnsw, known_kinds, [](const f2::Header& header) {
            if (header.id_bits != 32 || header.raw_type != f2::RawType::None) {
                throw f2::FormatError("HNSW index file stores 64-bit IDs or raw vectors");
            }
            // The header check has bounded dim by the blob limit.
            if (header.code_bits == 0 ||
                !supported_dim(
                    RotatorType::FhtBlockRotator, static_cast<size_t>(header.dim)
                )) {
                throw f2::FormatError(
                    "HNSW index file has an invalid code width or dimension"
                );
            }
            if (header.num_points == 0 ||
                header.num_points > buffer::kSearchBufferMaxPointCount) {
                throw f2::FormatError(
                    "HNSW index file has an invalid point count " +
                    std::to_string(header.num_points)
                );
            }
        }
    );
    const f2::Header& header = reader.header();
    metric_ = index_detail::StoredMetric(f2::metric_type(header.metric));
    dim_ = static_cast<size_t>(header.dim);
    padded_dim_ = static_cast<size_t>(header.padded_dim);
    ex_bits_ = header.code_bits - 1;
    seed_ = header.seed;
    const auto element_count = static_cast<size_t>(header.num_points);

    const std::vector<uint8_t> params =
        reader.read_all(reader.require(kParamsSection, kParamsBytes));
    max_elements_ = static_cast<size_t>(f2::get_u64(params.data()));
    num_clusters_ = static_cast<size_t>(f2::get_u64(params.data() + 8));
    M_ = static_cast<size_t>(f2::get_u64(params.data() + 16));
    upper_layer_max_degree_ = static_cast<size_t>(f2::get_u64(params.data() + 24));
    base_layer_max_degree_ = static_cast<size_t>(f2::get_u64(params.data() + 32));
    ef_construction_ = static_cast<size_t>(f2::get_u64(params.data() + 40));
    const uint64_t multiplier_bits = f2::get_u64(params.data() + 48);
    std::memcpy(&level_multiplier_, &multiplier_bits, sizeof(level_multiplier_));
    max_level_ = static_cast<int>(static_cast<int32_t>(f2::get_u32(params.data() + 56)));
    const uint64_t entry_point = f2::get_u64(params.data() + 64);
    if (max_elements_ < element_count ||
        max_elements_ > buffer::kSearchBufferMaxPointCount || num_clusters_ == 0 ||
        num_clusters_ > buffer::kSearchBufferMaxPointCount || M_ < 2 || M_ > kMaxM ||
        upper_layer_max_degree_ != M_ || base_layer_max_degree_ != 2 * M_ ||
        ef_construction_ < M_ || !std::isfinite(level_multiplier_) ||
        level_multiplier_ <= 0.0 || max_level_ < 0 || entry_point >= element_count ||
        f2::get_u32(params.data() + 60) != 0) {
        throw f2::FormatError("HNSW index file has invalid graph parameters");
    }
    entry_point_id_ = static_cast<PID>(entry_point);
    set_record_layout();

    rabitqlib::detail::DecodedRotator rotator = reader.read_rotator_section();
    // HNSW stores only FHT rotations.
    if (rotator.rotator->type() == RotatorType::MatrixRotator) {
        throw f2::FormatError("HNSW index file rotator does not match its dimensions");
    }
    rotator_ = std::move(rotator.rotator);

    const size_t centroids_bytes = sizeof(float) * num_clusters_ * padded_dim_;
    const f2::Section& centroids = reader.require(kCentroidsSection, centroids_bytes);
    const f2::Section& records =
        reader.require(kRecordsSection, element_count * level0_record_bytes_);
    const std::vector<uint8_t> levels =
        reader.read_all(reader.require(kLevelsSection, sizeof(uint32_t) * element_count));
    uint64_t upper_bytes = 0;
    element_levels_ = std::vector<int>(max_elements_);
    for (size_t i = 0; i < element_count; ++i) {
        const uint32_t level = f2::get_u32(levels.data() + (sizeof(uint32_t) * i));
        if (level > static_cast<uint32_t>(max_level_)) {
            throw f2::FormatError("HNSW index file has a point above the maximum level");
        }
        element_levels_[i] = static_cast<int>(level);
        // Guard the sum, so that a wrapped total cannot match the section size.
        const uint64_t bytes = uint64_t{level} * upper_layer_links_bytes_;
        if (bytes > std::numeric_limits<uint64_t>::max() - upper_bytes) {
            throw f2::FormatError("HNSW index file has an invalid level structure");
        }
        upper_bytes += bytes;
    }
    const f2::Section& upper = reader.require(kUpperLinksSection, upper_bytes);

    centroids_memory_.reset(memory::huge_page_allocate<char>(centroids_bytes));
    f2::SectionInput centroids_input = reader.open(centroids);
    centroids_input.read(centroids_memory_.get(), centroids_bytes);
    data_level0_memory_.reset(
        memory::huge_page_allocate<char>(max_elements_ * level0_record_bytes_)
    );
    f2::SectionInput records_input = reader.open(records);
    records_input.read(data_level0_memory_.get(), element_count * level0_record_bytes_);
    link_list_locks_ = std::vector<std::mutex>(max_elements_);
    link_lists_.reserve(max_elements_);
    link_lists_.resize(element_count);
    f2::SectionInput upper_input = reader.open(upper);
    for (size_t i = 0; i < element_count; ++i) {
        const size_t bytes =
            static_cast<size_t>(element_levels_[i]) * upper_layer_links_bytes_;
        if (bytes == 0) {
            continue;
        }
        link_lists_[i].reset(static_cast<char*>(std::malloc(bytes)));
        if (link_lists_[i] == nullptr) {
            throw std::bad_alloc();
        }
        upper_input.read(link_lists_[i].get(), bytes);
    }
    num_stored_points_ = element_count;
    validate_graph();
    move_points_to_labels();
    read_only_ = reader.read_only();
}

void HierarchicalNSW::validate_graph() {
    const auto invalid = []() -> void {
        throw FormatError("HNSW index file is invalid or truncated");
    };
    const size_t element_count = num_stored_points_;
    for (size_t i = 0; i < element_count; ++i) {
        const char* row = data_level0_memory_.get() + i * level0_record_bytes_;
        PID cluster_id = 0;
        uint16_t level0_degree = 0;
        std::memcpy(&level0_degree, row, sizeof(level0_degree));
        std::memcpy(&cluster_id, row + level0_links_bytes_, sizeof(cluster_id));
        if ((cluster_id & ~kRemovedMask) >= num_clusters_ ||
            level0_degree > base_layer_max_degree_) {
            invalid();
        }
        num_removed_ += (cluster_id & kRemovedMask) != 0;
        for (size_t edge = 0; edge < level0_degree; ++edge) {
            PID neighbor = 0;
            std::memcpy(&neighbor, row + sizeof(PID) + edge * sizeof(PID), sizeof(PID));
            if (neighbor >= element_count) {
                invalid();
            }
        }
        for (int level = 0; level < element_levels_[i]; ++level) {
            const char* link = link_lists_[i].get() + level * upper_layer_links_bytes_;
            uint16_t degree = 0;
            std::memcpy(&degree, link, sizeof(degree));
            if (degree > upper_layer_max_degree_) {
                invalid();
            }
            for (size_t edge = 0; edge < degree; ++edge) {
                PID neighbor = 0;
                std::memcpy(
                    &neighbor, link + sizeof(PID) + edge * sizeof(PID), sizeof(PID)
                );
                if (neighbor >= element_count) {
                    invalid();
                }
            }
        }
    }
    for (size_t i = 0; i < element_count; ++i) {
        for (int level = 1; level <= element_levels_[i]; ++level) {
            const char* link = link_lists_[i].get() +
                               (static_cast<size_t>(level) - 1) * upper_layer_links_bytes_;
            uint16_t degree = 0;
            std::memcpy(&degree, link, sizeof(degree));
            for (size_t edge = 0; edge < degree; ++edge) {
                PID neighbor = 0;
                std::memcpy(
                    &neighbor, link + sizeof(PID) + edge * sizeof(PID), sizeof(PID)
                );
                if (element_levels_[neighbor] < level) {
                    invalid();
                }
            }
        }
    }
    if (element_count != 0 && element_levels_[entry_point_id_] != max_level_) {
        invalid();
    }
}

// Files from releases up to 0.9 can hold points in slots that differ from their labels: a
// multi-threaded first add took slots in thread order.
void HierarchicalNSW::move_points_to_labels() {
    const auto element_count = static_cast<PID>(num_stored_points_);
    PID first_moved = 0;
    while (first_moved < element_count && external_label(first_moved) == first_moved) {
        ++first_moved;
    }
    if (first_moved == element_count) {
        return;
    }

    // The swaps below end only if the labels are a permutation of the slots.
    std::vector<PID> labels(element_count);
    std::vector<bool> seen(element_count);
    for (PID i = 0; i < element_count; ++i) {
        const PID label = external_label(i);
        if (label >= element_count || seen[label]) {
            throw FormatError("HNSW index file is invalid or truncated");
        }
        seen[label] = true;
        labels[i] = label;
    }

    // Links beyond a list's count hold stale IDs, so only the counted ones change.
    const auto relabel = [&labels](PID* links) {
        PID* neighbors = links + 1;
        const size_t degree = link_count(links);
        for (size_t edge = 0; edge < degree; ++edge) {
            neighbors[edge] = labels[neighbors[edge]];
        }
    };
    for (PID i = 0; i < element_count; ++i) {
        relabel(level0_links(i));
        for (int level = 1; level <= element_levels_[i]; ++level) {
            relabel(upper_layer_links(i, level));
        }
    }
    entry_point_id_ = labels[entry_point_id_];

    // Every swap puts the point in slot i into the slot of its label.
    for (PID i = first_moved; i < element_count; ++i) {
        for (PID label = external_label(i); label != i; label = external_label(i)) {
            char* record = data_level0_memory_.get() + (i * level0_record_bytes_);
            std::swap_ranges(
                record,
                record + level0_record_bytes_,
                data_level0_memory_.get() + (label * level0_record_bytes_)
            );
            std::swap(link_lists_[i], link_lists_[label]);
            std::swap(element_levels_[i], element_levels_[label]);
        }
    }
}

}  // namespace rabitqlib::hnsw
