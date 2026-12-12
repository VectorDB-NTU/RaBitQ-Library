#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <ios>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "../core/blob.hpp"
#include "rabitqlib/core/encoder.hpp"
#include "rabitqlib/core/metric.hpp"
#include "rabitqlib/core/rotator.hpp"
#include "rabitqlib/index/format_error.hpp"
#include "rabitqlib/index/symqg/qg.hpp"
#include "rabitqlib/index/types.hpp"
#include "rabitqlib/utils/io.hpp"

namespace rabitqlib::symqg {

namespace {
// Native-endian numeric tag; little-endian files contain the bytes "QTIBARGQ".
constexpr uint64_t kFormatMagic = 0x5147524142495451ULL;
constexpr uint32_t kFormatVersion = 1;
}  // namespace

// The earlier layouts: the versioned one and the headerless raw-vector one.
void QuantizedGraph<float>::read_legacy(std::ifstream& input, const char* filename) {
    auto read_exact = [&](void* destination, size_t bytes, const char* field) {
        if (bytes > static_cast<size_t>(std::numeric_limits<std::streamsize>::max())) {
            throw FormatError("QuantizedGraph field is too large to read");
        }
        input.read(
            reinterpret_cast<char*>(destination), static_cast<std::streamsize>(bytes)
        );
        if (!input) {
            throw FormatError(
                std::string("QuantizedGraph file is truncated while reading ") + field
            );
        }
    };
    auto read_value = [&](auto& value, const char* field) {
        read_exact(&value, sizeof(value), field);
    };

    uint64_t magic = 0;
    read_value(magic, "format marker");
    if (magic == kFormatMagic) {
        uint32_t version = 0;
        read_value(version, "format version");
        if (version != kFormatVersion) {
            throw FormatError("QuantizedGraph file version is unsupported");
        }
    } else {
        // Files produced before qg-quant have no header and always contain raw vectors.
        input.clear();
        input.seekg(0);
    }

    size_t stored_padded_dim = 0;
    read_value(max_elements_, "point count");
    read_value(max_degree_, "degree bound");
    read_value(dim_, "dimension");
    read_value(stored_padded_dim, "padded dimension");
    read_value(entry_point_id_, "entry point");
    RotatorType rotator_type{};
    read_value(rotator_type, "rotator type");
    MetricType stored_metric = METRIC_L2;
    read_value(stored_metric, "metric type");
    metric_ = index_detail::StoredMetric::from_kernel(stored_metric);
    if (magic == kFormatMagic) {
        read_value(quantization_bits_, "quantization bits");
    } else {
        quantization_bits_ = 0;
    }

    try {
        validate_configuration(rotator_type);
    } catch (const std::invalid_argument& error) {
        throw FormatError(error.what());  // stored settings that do not fit
    }
    // These layouts predate FHT/block rotation.
    if (rotator_type == RotatorType::FhtBlockRotator) {
        throw FormatError("QuantizedGraph rotator type is invalid");
    }
    if (stored_padded_dim < dim_ || stored_padded_dim % 32 != 0) {
        throw FormatError("QuantizedGraph file has an invalid padded dimension");
    }
    // Older files use 64-coordinate padding. Their saved rotation and codes must
    // retain that dimension, including when initialize() allocates the row storage.
    padded_dim_ = stored_padded_dim;
    size_t centroid_bytes = 0;
    size_t data_bytes = 0;
    size_t expected_payload_bytes = 0;
    try {
        initialize_layout();
        centroid_bytes =
            quantization_bits_ == 0 ? 0 : checked_multiply(padded_dim_, sizeof(float));
        data_bytes = checked_multiply(max_elements_, record_bytes_);
        const std::optional<size_t> rotator_bytes = rabitqlib::detail::rotator_body_bytes(
            *rabitqlib::detail::find_rotator_traits(rotator_type),
            sizeof(float),
            dim_,
            padded_dim_
        );
        if (!rotator_bytes.has_value()) {
            throw std::length_error("QuantizedGraph rotator size overflows");
        }
        expected_payload_bytes =
            checked_add(checked_add(centroid_bytes, data_bytes), *rotator_bytes);
    } catch (const std::length_error&) {
        throw FormatError("QuantizedGraph file describes records too large to address");
    }

    const auto payload_position = input.tellg();
    if (payload_position < 0) {
        throw std::runtime_error("QuantizedGraph cannot determine payload position");
    }
    const size_t file_size = get_filesize(filename);
    const size_t payload_offset = static_cast<size_t>(payload_position);
    if (payload_offset > file_size ||
        file_size - payload_offset != expected_payload_bytes) {
        throw FormatError("QuantizedGraph payload size is invalid");
    }

    try {
        initialize(rotator_type, false);
    } catch (const std::invalid_argument& error) {
        // Dimensions the stored rotation does not support, such as FHT/Kac below 64.
        throw FormatError(std::string("QuantizedGraph file is invalid: ") + error.what());
    }

    if (quantization_bits_ != 0) {
        centroid_.resize(padded_dim_);
        read_exact(centroid_.data(), centroid_bytes, "quantization centroid");
    }

    read_exact(get_row_data(0), data_bytes, "graph data");

    for (PID source = 0; source < max_elements_; ++source) {
        const auto neighbors = get_neighbors(source);
        for (size_t i = 0; i < max_degree_; ++i) {
            if (neighbors[i] >= max_elements_) {
                throw FormatError("QuantizedGraph neighbor ID is invalid");
            }
        }
    }

    rotator_->load(input);
    if (!input) {
        throw FormatError("QuantizedGraph file is truncated while reading rotator");
    }
}

}  // namespace rabitqlib::symqg
