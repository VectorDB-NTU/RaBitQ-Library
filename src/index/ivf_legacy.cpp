#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <ios>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "../core/blob.hpp"
#include "hnsw_sidecar.hpp"
#include "ivf_initializer.hpp"
#include "ivf_internal.hpp"  // IWYU pragma: keep (inline member definitions)
#include "rabitqlib/core/encoder.hpp"
#include "rabitqlib/core/metric.hpp"
#include "rabitqlib/core/rotator.hpp"
#include "rabitqlib/fastscan/encoder.hpp"
#include "rabitqlib/fastscan/pack_codes.hpp"
#include "rabitqlib/index/format_error.hpp"
#include "rabitqlib/index/ivf/cluster.hpp"
#include "rabitqlib/index/ivf/ivf.hpp"
#include "rabitqlib/index/types.hpp"
#include "rabitqlib/utils/path.hpp"
#include "rabitqlib/utils/tools.hpp"
#include "search_buffer.hpp"

namespace rabitqlib::ivf {

// The earlier layouts: RABQIDX1, the raw-vector v1 layout and the unversioned one.
void IVF::read_legacy(std::ifstream& input, const char* filename) {
    // Every group of reads is checked before its values are used.
    const auto check_read = [&input] {
        if (!input) {
            throw FormatError("IVF index file is truncated");
        }
    };
    input.seekg(0, std::ios::end);
    const auto file_bytes = static_cast<size_t>(input.tellg());
    input.seekg(0);
    uint64_t magic = 0;
    input.read(reinterpret_cast<char*>(&magic), sizeof(magic));
    check_read();
    const bool explicit_padding = magic == kFormatMagic;
    if (explicit_padding) {
        uint32_t version = 0, flags = 0;
        uint64_t stored_padded_dim = 0;
        input.read(reinterpret_cast<char*>(&version), sizeof(version));
        input.read(reinterpret_cast<char*>(&flags), sizeof(flags));
        input.read(reinterpret_cast<char*>(&stored_padded_dim), sizeof(stored_padded_dim));
        check_read();
        if (version != 1 && version != kFormatVersion) {
            throw FormatError("Unsupported IVF index version");
        }
        if (flags > 1 || stored_padded_dim > std::numeric_limits<size_t>::max()) {
            throw FormatError("Invalid IVF index metadata");
        }
        raw_reranking_ = flags == 1;
        padded_dim_ = static_cast<size_t>(stored_padded_dim);
        if (version >= 2) {
            uint32_t initializer = 0;
            input.read(reinterpret_cast<char*>(&initializer), sizeof(initializer));
            check_read();
            if (initializer < static_cast<uint32_t>(InitializerType::Flat) ||
                initializer > static_cast<uint32_t>(InitializerType::HNSW)) {
                throw FormatError("Invalid IVF initializer type in index file");
            }
            initializer_type_ = static_cast<InitializerType>(initializer);
        }
    } else if (magic == kRawFormatMagic) {
        raw_reranking_ = true;
        uint32_t version = 0;
        input.read(reinterpret_cast<char*>(&version), sizeof(version));
        check_read();
        if (version != kRawFormatVersion) {
            throw FormatError("Unsupported raw IVF index version");
        }
    } else {
        input.seekg(0);
    }

    // Load metadata
    input.read(reinterpret_cast<char*>(&max_elements_), sizeof(size_t));
    input.read(reinterpret_cast<char*>(&dim_), sizeof(size_t));
    input.read(reinterpret_cast<char*>(&num_clusters_), sizeof(size_t));
    input.read(reinterpret_cast<char*>(&ex_bits_), sizeof(size_t));
    RotatorType rotator_type{};
    input.read(reinterpret_cast<char*>(&rotator_type), sizeof(rotator_type));
    MetricType stored_metric = METRIC_L2;
    input.read(reinterpret_cast<char*>(&stored_metric), sizeof(stored_metric));
    metric_ = index_detail::StoredMetric::from_kernel(stored_metric);
    check_read();
    // Missing routing metadata means a historical file. Its payload layout must
    // follow the original threshold, independently of the current Auto policy.
    if (initializer_type_ == InitializerType::Auto) {
        initializer_type_ = num_clusters_ < kHistoricalHnswMinClusters
                                ? InitializerType::Flat
                                : InitializerType::HNSW;
    }
    if ((metric_.kernel() != METRIC_L2 && metric_.kernel() != METRIC_IP) ||
        max_elements_ == 0 || max_elements_ > buffer::kSearchBufferMaxPointCount ||
        dim_ == 0 || num_clusters_ == 0 ||
        num_clusters_ > buffer::kSearchBufferMaxPointCount || ex_bits_ > 8 ||
        (raw_reranking_ && ex_bits_ != 0) ||
        dim_ > (std::numeric_limits<size_t>::max() / 32) - 64) {
        throw FormatError("Invalid IVF index metadata");
    }
    if (!explicit_padding) {
        // Both historical formats omit padded_dim and always used 64-coordinate blocks.
        padded_dim_ = round_up_to_multiple(dim_, 64);
    }
    if (padded_dim_ < dim_ || padded_dim_ % 32 != 0 ||
        padded_dim_ > (std::numeric_limits<size_t>::max() / 32) - 64) {
        throw FormatError("Invalid padded dimension in IVF index file");
    }
    // Bound every payload by the actual file before allocating or multiplying sizes.
    size_t remaining = file_bytes - static_cast<size_t>(input.tellg());
    const auto consume = [&remaining](size_t count, size_t bytes) {
        if (bytes != 0 && count > remaining / bytes) {
            throw FormatError("Invalid or truncated IVF index payload");
        }
        remaining -= count * bytes;
    };
    consume(num_clusters_, sizeof(size_t));
    consume(max_elements_, sizeof(PID));
    consume(max_elements_, rerank_vector_bytes());
    // These layouts predate FHT/block rotation.
    if (rotator_type != RotatorType::MatrixRotator &&
        rotator_type != RotatorType::FhtKacRotator) {
        throw FormatError("Invalid IVF rotator type");
    }
    const std::optional<size_t> rotator_bytes = rabitqlib::detail::rotator_body_bytes(
        *rabitqlib::detail::find_rotator_traits(rotator_type),
        sizeof(float),
        dim_,
        padded_dim_
    );
    if (!rotator_bytes.has_value()) {
        throw FormatError("Invalid or truncated IVF index payload");
    }
    consume(1, *rotator_bytes);
    if (initializer_type_ != InitializerType::HNSW) {
        consume(num_clusters_, sizeof(float) * padded_dim_);
    }
    if (initializer_type_ == InitializerType::FlatRaBitQ) {
        consume(padded_dim_, sizeof(float));
        consume(div_round_up(num_clusters_, fastscan::kBatchSize), batch_bytes());
    }

    // Load the number of points in each cluster
    std::vector<size_t> cluster_sizes(num_clusters_, 0);
    input.read(
        reinterpret_cast<char*>(cluster_sizes.data()),
        static_cast<std::streamsize>(sizeof(size_t) * num_clusters_)
    );
    check_read();

    size_t total = 0;
    for (size_t size : cluster_sizes) {
        if (size > max_elements_ - total) {
            throw FormatError("Invalid cluster counts in IVF index file");
        }
        total += size;
        consume(div_round_up(size, fastscan::kBatchSize), batch_bytes());
    }
    if (total != max_elements_) {
        throw FormatError("Invalid cluster counts in IVF index file");
    }
    try {
        rotator_ = rotator_impl::make_rotator_for_loading(dim_, rotator_type, padded_dim_);
    } catch (const std::invalid_argument& error) {
        // Dimensions the stored rotation does not support, such as FHT/Kac below 64.
        throw FormatError(std::string("Invalid IVF rotator dimensions: ") + error.what());
    }

    // Load rotator
    rotator_->load(input);
    check_read();

    // Load data: initializer payload, then all batch data, all ex data and all IDs,
    // each in cluster order
    allocate_storage(cluster_sizes);
    if (initializer_type_ == InitializerType::HNSW) {
        // These layouts kept the routing graph in a sidecar file beside the index.
        const std::string sidecar = std::string(filename) + detail::kHnswSidecarSuffix;
        std::ifstream graph(
            io_impl::filesystem_path(sidecar), std::ios::binary | std::ios::ate
        );
        if (!graph) {
            throw std::runtime_error("Cannot open HNSW centroid sidecar");
        }
        const auto graph_bytes =
            static_cast<uint64_t>(static_cast<std::streamoff>(graph.tellg()));
        graph.seekg(0);
        initializer_->read(graph, graph_bytes);
    } else {
        initializer_->read(input, flat_routing_bytes());
    }
    for (size_t i = 0; i < num_clusters_; ++i) {
        input.read(
            cluster_storage_[i].batch_data(),
            static_cast<std::streamsize>(batch_data_bytes(cluster_sizes[i]))
        );
    }
    if (has_rerank_data()) {
        for (size_t i = 0; i < num_clusters_; ++i) {
            input.read(
                cluster_storage_[i].rerank_data(),
                static_cast<std::streamsize>(rerank_data_bytes(cluster_sizes[i]))
            );
        }
    }
    for (size_t i = 0; i < num_clusters_; ++i) {
        input.read(
            reinterpret_cast<char*>(cluster_storage_[i].ids()),
            static_cast<std::streamsize>(ids_bytes(cluster_sizes[i]))
        );
    }
    check_read();
    if (remaining != 0) {
        throw FormatError("IVF index file has unexpected trailing data");
    }
    complete_load(cluster_sizes);
}

}  // namespace rabitqlib::ivf
