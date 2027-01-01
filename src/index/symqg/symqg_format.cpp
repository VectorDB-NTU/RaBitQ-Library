#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <ios>
#include <istream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "../../core/blob.hpp"
#include "../format/file_replacement.hpp"
#include "../format/format2.hpp"
#include "rabitqlib/core/encoder.hpp"
#include "rabitqlib/core/rotator.hpp"
#include "rabitqlib/index/format_error.hpp"
#include "rabitqlib/index/types.hpp"
#include "rabitqlib/utils/io.hpp"
#include "rabitqlib/utils/path.hpp"
#include "symqg.hpp"

namespace rabitqlib::symqg {

namespace {
// Index format 2 sections of SymphonyQG (docs/formats.md, "Section kinds").
constexpr uint32_t kParamsSection = 768;
constexpr uint32_t kCentroidSection = 769;
constexpr uint32_t kRecordsSection = 770;
constexpr size_t kParamsBytes = 32;
// The stored initialization: 0 is unknown.
constexpr uint32_t kInitPiPNN = 1;
constexpr uint32_t kInitRandom = 2;
}  // namespace

void QuantizedGraph<float>::save(const char* filename) const {
    if (!ready_ || rotator_ == nullptr) {
        throw std::logic_error("QuantizedGraph must be built or loaded before save");
    }
    if (filename == nullptr || filename[0] == '\0') {
        throw std::invalid_argument("QuantizedGraph save filename must not be empty");
    }
    if (read_only_) {
        throw std::logic_error(
            "QuantizedGraph was loaded from a file with features this release cannot "
            "update, so it cannot save"
        );
    }
    index_detail::save_replacing(filename, [this, filename](const std::string& path) {
        std::ofstream output(io_impl::filesystem_path(path), std::ios::binary);
        if (!output.is_open()) {
            // path may be a temporary file, so name the requested one.
            throw std::runtime_error(
                std::string("SymphonyQG cannot open index file for writing: ") + filename
            );
        }
        write_file(output);
    });
}

void QuantizedGraph<float>::write_file(std::ofstream& output) const {
    namespace f2 = index_detail::format2;
    output.exceptions(std::ios::badbit | std::ios::failbit);

    f2::Header header;
    header.index_kind = f2::IndexKind::SymphonyQg;
    header.metric = f2::header_metric(metric_type());
    header.dim = dim_;
    header.padded_dim = padded_dim_;
    header.code_bits = static_cast<uint32_t>(quantization_bits_);
    header.raw_type = quantization_bits_ == 0 ? f2::RawType::Float32 : f2::RawType::None;
    header.id_bits = 32;
    if (seed_known_) {
        header.seed = seed_;
    }
    header.num_points = max_elements_;

    std::vector<uint8_t> rotator(rabitqlib::detail::rotator_blob_bytes(*rotator_));
    rabitqlib::detail::encode_rotator_blob(*rotator_, seed(), rotator.data());
    std::array<uint8_t, kParamsBytes> params{};
    f2::put_u64(params.data(), max_degree_);
    f2::put_u64(params.data() + 8, entry_point_id_);
    f2::put_u64(params.data() + 16, ef_construction_);
    uint32_t init = 0;
    if (initialization_.has_value()) {
        init = *initialization_ == QGInitialization::PiPNN ? kInitPiPNN : kInitRandom;
    }
    f2::put_u32(params.data() + 24, init);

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
    };
    if (quantization_bits_ != 0) {
        sections.push_back(
            {kCentroidSection,
             f2::kSectionRequired,
             padded_dim_ * sizeof(float),
             [this](f2::SectionSink& sink) {
                 sink.write(centroid_.data(), padded_dim_ * sizeof(float));
             }}
        );
    }
    const size_t data_bytes = checked_multiply(max_elements_, record_bytes_);
    sections.push_back(
        {kRecordsSection,
         f2::kSectionRequired,
         data_bytes,
         [this, data_bytes](f2::SectionSink& sink) {
             sink.write(get_row_data(0), data_bytes);
         }}
    );
    f2::write_file(output, header, sections, RABITQ_LIBRARY_VERSION);
    output.close();
}

void QuantizedGraph<float>::read_format2(std::istream& input) {
    namespace f2 = index_detail::format2;
    const std::vector<uint32_t> known_kinds = {
        f2::kRotatorSection, kParamsSection, kCentroidSection, kRecordsSection};
    f2::Reader reader(
        input, f2::IndexKind::SymphonyQg, known_kinds, [](const f2::Header& header) {
            const bool raw =
                header.code_bits == 0 && header.raw_type == f2::RawType::Float32;
            const bool quantized = (header.code_bits == 4 || header.code_bits == 8) &&
                                   header.raw_type == f2::RawType::None;
            if (header.id_bits != 32 || (!raw && !quantized)) {
                throw f2::FormatError(
                    "QuantizedGraph index file stores neither raw vectors nor 4- or 8-bit "
                    "codes with 32-bit IDs"
                );
            }
            if (header.seed.has_value() &&
                *header.seed > std::numeric_limits<uint32_t>::max()) {
                throw f2::FormatError("QuantizedGraph index file has a seed above 32 bits");
            }
        }
    );
    const f2::Header& header = reader.header();
    metric_ = index_detail::StoredMetric(f2::metric_type(header.metric));
    dim_ = static_cast<size_t>(header.dim);
    padded_dim_ = static_cast<size_t>(header.padded_dim);
    quantization_bits_ = header.code_bits;
    max_elements_ = static_cast<size_t>(header.num_points);
    seed_known_ = header.seed.has_value();
    seed_ = static_cast<uint32_t>(header.seed.value_or(0));

    rabitqlib::detail::DecodedRotator rotator = reader.read_rotator_section();
    const RotatorType rotator_type = rotator.rotator->type();

    const std::vector<uint8_t> params =
        reader.read_all(reader.require(kParamsSection, kParamsBytes));
    const uint64_t max_degree = f2::get_u64(params.data());
    const uint64_t entry_point = f2::get_u64(params.data() + 8);
    const uint32_t init = f2::get_u32(params.data() + 24);
    if (max_degree > max_elements_ || entry_point >= max_elements_ || init > kInitRandom ||
        f2::get_u32(params.data() + 28) != 0) {
        throw f2::FormatError("QuantizedGraph index file has invalid graph parameters");
    }
    max_degree_ = static_cast<size_t>(max_degree);
    entry_point_id_ = static_cast<PID>(entry_point);
    ef_construction_ = static_cast<size_t>(f2::get_u64(params.data() + 16));
    if (init != 0) {
        initialization_ =
            init == kInitPiPNN ? QGInitialization::PiPNN : QGInitialization::Random;
    }
    try {
        validate_configuration(rotator_type);
    } catch (const std::invalid_argument& error) {
        throw f2::FormatError(
            std::string("QuantizedGraph index file is invalid: ") + error.what()
        );
    }

    size_t data_bytes = 0;
    try {
        initialize_layout();
        data_bytes = checked_multiply(max_elements_, record_bytes_);
    } catch (const std::length_error&) {
        throw f2::FormatError(
            "QuantizedGraph index file describes records too large to address"
        );
    }
    const f2::Section* centroid = nullptr;
    if (quantization_bits_ != 0) {
        centroid = &reader.require(kCentroidSection, padded_dim_ * sizeof(float));
    } else if (reader.find(kCentroidSection) != nullptr) {
        throw f2::FormatError(
            "QuantizedGraph index file has a centroid but stores raw vectors"
        );
    }
    const f2::Section& records = reader.require(kRecordsSection, data_bytes);

    initialize(rotator_type, false);
    rotator_ = std::move(rotator.rotator);
    if (centroid != nullptr) {
        centroid_.resize(padded_dim_);
        reader.open(*centroid).read(centroid_.data(), padded_dim_ * sizeof(float));
    }
    reader.open(records).read(get_row_data(0), data_bytes);
    read_only_ = reader.read_only();
    for (PID source = 0; source < max_elements_; ++source) {
        const auto neighbors = get_neighbors(source);
        for (size_t i = 0; i < max_degree_; ++i) {
            if (neighbors[i] >= max_elements_) {
                throw FormatError("QuantizedGraph neighbor ID is invalid");
            }
        }
    }
}

void QuantizedGraph<float>::load(const char* filename) {
    if (filename == nullptr || filename[0] == '\0') {
        throw std::invalid_argument("QuantizedGraph load filename must not be empty");
    }
    if (!file_exists(filename)) {
        throw std::runtime_error(
            std::string("SymphonyQG index file does not exist: ") + filename
        );
    }

    std::ifstream input(io_impl::filesystem_path(filename), std::ios::binary);
    if (!input.is_open()) {
        throw std::runtime_error(
            std::string("SymphonyQG cannot open index file: ") + filename
        );
    }

    // Keep the current graph intact until the complete file has been validated.
    QuantizedGraph<float> loaded;
    if (index_detail::format2::has_magic(
            input, index_detail::format2::IndexKind::SymphonyQg
        )) {
        loaded.read_format2(input);
    } else {
        loaded.read_legacy(input, filename);
    }
    loaded.ready_ = true;
    *this = std::move(loaded);
}

}  // namespace rabitqlib::symqg
