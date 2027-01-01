#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <ios>
#include <istream>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "../../core/blob.hpp"
#include "../common/search_buffer.hpp"
#include "../format/file_replacement.hpp"
#include "../format/format2.hpp"
#include "ivf.hpp"
#include "ivf_cluster.hpp"
#include "ivf_initializer.hpp"
#include "ivf_internal.hpp"
#include "rabitqlib/core/rotator.hpp"
#include "rabitqlib/fastscan/data_layout.hpp"
#include "rabitqlib/fastscan/encoder.hpp"
#include "rabitqlib/fastscan/pack_codes.hpp"
#include "rabitqlib/index/format_error.hpp"
#include "rabitqlib/index/types.hpp"
#include "rabitqlib/utils/path.hpp"
#include "rabitqlib/utils/tools.hpp"

namespace rabitqlib::ivf {

namespace {
using index_detail::format2::get_u32;
using index_detail::format2::get_u64;
using index_detail::format2::put_u32;
using index_detail::format2::put_u64;

// Index format 2 sections of IVF-RaBitQ (docs/formats.md, "Section kinds").
constexpr uint32_t kParamsSection = 256;
constexpr uint32_t kClusterSizesSection = 257;
constexpr uint32_t kFlatRoutingSection = 258;
constexpr uint32_t kFlatRaBitQRoutingSection = 259;
constexpr uint32_t kHnswRoutingSection = 260;
constexpr uint32_t kCodesSection = 261;
constexpr uint32_t kRerankSection = 262;
constexpr uint32_t kIdsSection = 263;
constexpr size_t kParamsBytes = 16;
// The rotator blob stores dimensions in 32 bits, up to the FHT/Kac limit.
constexpr size_t kMaxSavedDim = rotator_impl::FhtKacRotator::kMaxDim;

uint32_t routing_section(InitializerType type) {
    switch (type) {
        case InitializerType::Flat:
            return kFlatRoutingSection;
        case InitializerType::FlatRaBitQ:
            return kFlatRaBitQRoutingSection;
        default:
            return kHnswRoutingSection;
    }
}
}  // namespace

void IVF::save(const char* filename) const {
    if (!ready_) {
        throw std::logic_error("IVF index must be trained or loaded before save");
    }
    if (max_elements_ == 0) {
        throw std::logic_error("IVF index has no points to save; add points first");
    }
    if (filename == nullptr || filename[0] == '\0') {
        throw std::invalid_argument("IVF save filename must not be empty");
    }
    check_writable("save");
    if (dim_ > kMaxSavedDim) {
        throw std::invalid_argument(
            "IVF cannot save an index of more than " + std::to_string(kMaxSavedDim) +
            " dimensions"
        );
    }
    index_detail::save_replacing(filename, [this, filename](const std::string& path) {
        std::ofstream output(io_impl::filesystem_path(path), std::ios::binary);
        if (!output.is_open()) {
            // path may be a temporary file, so name the requested one.
            throw std::runtime_error(
                std::string("IVF cannot open index file for writing: ") + filename
            );
        }
        write_file(output);
    });
}

void IVF::write_file(std::ofstream& output) const {
    namespace f2 = index_detail::format2;
    output.exceptions(std::ios::failbit | std::ios::badbit);

    f2::Header header;
    header.index_kind = f2::IndexKind::Ivf;
    header.metric = f2::header_metric(metric_type());
    header.dim = dim_;
    header.padded_dim = padded_dim_;
    header.code_bits = raw_reranking_ ? 1 : static_cast<uint32_t>(ex_bits_ + 1);
    header.raw_type = raw_reranking_ ? f2::RawType::Float32 : f2::RawType::None;
    header.id_bits = 32;
    header.seed = seed_;
    header.num_points = max_elements_;

    std::vector<uint8_t> rotator(rabitqlib::detail::rotator_blob_bytes(*rotator_));
    rabitqlib::detail::encode_rotator_blob(*rotator_, seed_, rotator.data());
    std::array<uint8_t, kParamsBytes> params{};
    put_u64(params.data(), num_clusters_);
    put_u32(params.data() + 8, static_cast<uint32_t>(initializer_type_));
    std::vector<size_t> cluster_sizes(num_clusters_);
    std::vector<uint8_t> sizes(sizeof(uint64_t) * num_clusters_);
    uint64_t codes_bytes = 0;
    uint64_t rerank_bytes = 0;
    for (size_t i = 0; i < num_clusters_; ++i) {
        cluster_sizes[i] = clusters_[i].num();
        put_u64(sizes.data() + (sizeof(uint64_t) * i), cluster_sizes[i]);
        codes_bytes += batch_data_bytes(cluster_sizes[i]);
        rerank_bytes += has_rerank_data() ? rerank_data_bytes(cluster_sizes[i]) : 0;
    }
    f2::CountingStream routing_size;
    initializer_->write(routing_size);

    const auto bytes = [](const auto& buffer) {
        return
            [&buffer](f2::SectionSink& sink) { sink.write(buffer.data(), buffer.size()); };
    };
    std::vector<f2::SectionWrite> sections = {
        {f2::kRotatorSection, f2::kSectionRequired, rotator.size(), bytes(rotator)},
        {kParamsSection,
         f2::kSectionRequired | f2::kSectionChecksummed,
         params.size(),
         bytes(params)},
        {kClusterSizesSection,
         f2::kSectionRequired | f2::kSectionChecksummed,
         sizes.size(),
         bytes(sizes)},
        {routing_section(initializer_type_),
         f2::kSectionRequired,
         routing_size.count(),
         [this](f2::SectionSink& sink) {
             f2::SinkStream stream(sink);
             initializer_->write(stream);
         }},
        {kCodesSection,
         f2::kSectionRequired,
         codes_bytes,
         [&](f2::SectionSink& sink) {
             for (size_t i = 0; i < num_clusters_; ++i) {
                 sink.write(
                     cluster_storage_[i].batch_data(), batch_data_bytes(cluster_sizes[i])
                 );
             }
         }},
    };
    if (has_rerank_data()) {
        sections.push_back(
            {kRerankSection,
             f2::kSectionRequired,
             rerank_bytes,
             [&](f2::SectionSink& sink) {
                 for (size_t i = 0; i < num_clusters_; ++i) {
                     sink.write(
                         cluster_storage_[i].rerank_data(),
                         rerank_data_bytes(cluster_sizes[i])
                     );
                 }
             }}
        );
    }
    sections.push_back(
        {kIdsSection,
         f2::kSectionRequired,
         ids_bytes(max_elements_),
         [&](f2::SectionSink& sink) {
             for (size_t i = 0; i < num_clusters_; ++i) {
                 sink.write(cluster_storage_[i].ids(), ids_bytes(cluster_sizes[i]));
             }
         }}
    );
    f2::write_file(output, header, sections, RABITQ_LIBRARY_VERSION);
    output.close();
}

void IVF::load(const char* filename) {
    if (filename == nullptr || filename[0] == '\0') {
        throw std::invalid_argument("IVF load filename must not be empty");
    }
    std::ifstream input(io_impl::filesystem_path(filename), std::ios::binary);
    if (!input.is_open()) {
        throw std::runtime_error(std::string("IVF cannot open index file: ") + filename);
    }

    // Keep the current index intact until the complete file has been validated.
    IVF loaded;
    if (index_detail::format2::has_magic(input, index_detail::format2::IndexKind::Ivf)) {
        loaded.read_format2(input);
    } else {
        loaded.read_legacy(input, filename);
    }
    *this = std::move(loaded);
}

void IVF::read_format2(std::istream& input) {
    namespace f2 = index_detail::format2;
    const std::vector<uint32_t> known_kinds = {
        f2::kRotatorSection,
        kParamsSection,
        kClusterSizesSection,
        kFlatRoutingSection,
        kFlatRaBitQRoutingSection,
        kHnswRoutingSection,
        kCodesSection,
        kRerankSection,
        kIdsSection};
    f2::Reader reader(input, f2::IndexKind::Ivf, known_kinds, [](const f2::Header& header) {
        if (header.id_bits != 32) {
            throw f2::FormatError(
                "IVF index file has 64-bit IDs; IVF-RaBitQ stores 32 bits"
            );
        }
        if (header.raw_type == f2::RawType::Uint8) {
            throw f2::FormatError(
                "IVF index file has uint8 raw vectors, which IVF-RaBitQ lacks"
            );
        }
        if (header.code_bits == 0 ||
            (header.raw_type == f2::RawType::Float32 && header.code_bits != 1)) {
            throw f2::FormatError(
                "IVF index file has " + std::to_string(header.code_bits) +
                " code bits, which its raw vectors do not allow"
            );
        }
        if (header.num_points == 0 ||
            header.num_points > buffer::kSearchBufferMaxPointCount) {
            throw f2::FormatError(
                "IVF index file has an invalid point count " +
                std::to_string(header.num_points)
            );
        }
        if (header.seed.has_value() &&
            *header.seed > std::numeric_limits<uint32_t>::max()) {
            throw f2::FormatError("IVF index file has a seed above 32 bits");
        }
    });
    const f2::Header& header = reader.header();
    metric_ = index_detail::StoredMetric(f2::metric_type(header.metric));
    dim_ = static_cast<size_t>(header.dim);
    padded_dim_ = static_cast<size_t>(header.padded_dim);
    raw_reranking_ = header.raw_type == f2::RawType::Float32;
    ex_bits_ = raw_reranking_ ? 0 : header.code_bits - 1;
    max_elements_ = static_cast<size_t>(header.num_points);
    if (header.seed.has_value()) {
        seed_ = static_cast<uint32_t>(*header.seed);
    }

    const std::vector<uint8_t> params =
        reader.read_all(reader.require(kParamsSection, kParamsBytes));
    const uint64_t num_clusters = get_u64(params.data());
    const uint32_t initializer = get_u32(params.data() + 8);
    if (num_clusters == 0 || num_clusters > buffer::kSearchBufferMaxPointCount) {
        throw f2::FormatError(
            "IVF index file has an invalid cluster count " + std::to_string(num_clusters)
        );
    }
    if (initializer < static_cast<uint32_t>(InitializerType::Flat) ||
        initializer > static_cast<uint32_t>(InitializerType::HNSW) ||
        get_u32(params.data() + 12) != 0) {
        throw f2::FormatError("IVF index file has invalid routing parameters");
    }
    num_clusters_ = static_cast<size_t>(num_clusters);
    initializer_type_ = static_cast<InitializerType>(initializer);

    const std::vector<uint8_t> sizes = reader.read_all(
        reader.require(kClusterSizesSection, sizeof(uint64_t) * num_clusters_)
    );
    std::vector<size_t> cluster_sizes(num_clusters_);
    uint64_t total = 0;
    uint64_t codes_bytes = 0;
    uint64_t rerank_bytes = 0;
    for (size_t i = 0; i < num_clusters_; ++i) {
        const uint64_t size = get_u64(sizes.data() + (sizeof(uint64_t) * i));
        if (size > max_elements_ - total) {
            throw f2::FormatError("IVF index file cluster sizes exceed its point count");
        }
        total += size;
        cluster_sizes[i] = static_cast<size_t>(size);
        codes_bytes += batch_data_bytes(cluster_sizes[i]);
        rerank_bytes += has_rerank_data() ? rerank_data_bytes(cluster_sizes[i]) : 0;
    }
    if (total != max_elements_) {
        throw f2::FormatError(
            "IVF index file cluster sizes do not add up to its point count"
        );
    }

    rabitqlib::detail::DecodedRotator rotator = reader.read_rotator_section();
    rotator_ = std::move(rotator.rotator);

    const uint32_t routing_kind = routing_section(initializer_type_);
    for (const uint32_t kind :
         {kFlatRoutingSection, kFlatRaBitQRoutingSection, kHnswRoutingSection}) {
        if (kind != routing_kind && reader.find(kind) != nullptr) {
            throw f2::FormatError("IVF index file has routing data of another initializer");
        }
    }
    const f2::Section& routing = reader.require(
        routing_kind,
        initializer_type_ == InitializerType::HNSW
            ? std::nullopt
            : std::optional<uint64_t>(flat_routing_bytes())
    );
    const f2::Section& codes = reader.require(kCodesSection, codes_bytes);
    const f2::Section* rerank = nullptr;
    if (has_rerank_data()) {
        rerank = &reader.require(kRerankSection, rerank_bytes);
    } else if (reader.find(kRerankSection) != nullptr) {
        throw f2::FormatError(
            "IVF index file has rerank data that its code bits do not use"
        );
    }
    const f2::Section& ids = reader.require(kIdsSection, ids_bytes(max_elements_));

    allocate_storage(cluster_sizes);
    std::istream routing_input(input.rdbuf());
    routing_input.seekg(static_cast<std::streamoff>(routing.offset));
    initializer_->read(routing_input, routing.size);
    // Read each bulk section front to back: a seek per cluster would discard the file
    // buffer every time.
    f2::SectionInput codes_input = reader.open(codes);
    for (size_t i = 0; i < num_clusters_; ++i) {
        codes_input.read(
            cluster_storage_[i].batch_data(), batch_data_bytes(cluster_sizes[i])
        );
    }
    if (rerank != nullptr) {
        f2::SectionInput rerank_input = reader.open(*rerank);
        for (size_t i = 0; i < num_clusters_; ++i) {
            rerank_input.read(
                cluster_storage_[i].rerank_data(), rerank_data_bytes(cluster_sizes[i])
            );
        }
    }
    f2::SectionInput ids_input = reader.open(ids);
    for (size_t i = 0; i < num_clusters_; ++i) {
        ids_input.read(cluster_storage_[i].ids(), ids_bytes(cluster_sizes[i]));
    }
    complete_load(cluster_sizes);
    read_only_ = reader.read_only();
}

size_t IVF::flat_routing_bytes() const {
    const size_t centroids = sizeof(float) * num_clusters_ * padded_dim_;
    if (initializer_type_ == InitializerType::FlatRaBitQ) {
        return centroids + (sizeof(float) * padded_dim_) +
               (div_round_up(num_clusters_, fastscan::kBatchSize) * batch_bytes());
    }
    return centroids;
}

void IVF::complete_load(const std::vector<size_t>& cluster_sizes) {
    for (size_t i = 0; i < num_clusters_; ++i) {
        for (PID id : cluster_storage_[i].id_storage) {
            if (id >= max_elements_ || id >= buffer::kSearchBufferCheckedMask) {
                throw FormatError("Invalid point ID in IVF index file");
            }
        }
    }

    create_cluster_views(cluster_sizes);
    // Removal markers are already persisted, including in historical files.
    // Count only logical rows: FastScan padding lanes are not stored points.
    for (const auto& cluster : clusters_) {
        for (size_t first = 0; first < cluster.num(); first += fastscan::kBatchSize) {
            ConstBatchDataMap<float> batch(
                cluster.batch_data() + (first / fastscan::kBatchSize) * batch_bytes(),
                padded_dim_
            );
            const size_t batch_size = std::min(fastscan::kBatchSize, cluster.num() - first);
            for (size_t lane = 0; lane < batch_size; ++lane) {
                num_removed_ += batch.f_add()[lane] == kRemovedFAdd;
            }
        }
    }
    ready_ = true;
}

}  // namespace rabitqlib::ivf
