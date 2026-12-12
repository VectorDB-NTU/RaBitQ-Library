#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <ios>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <vector>

#include "hnsw_dispatch.hpp"
#include "hnsw_quant.hpp"
#include "rabitqlib/core/encoder.hpp"
#include "rabitqlib/core/metric.hpp"
#include "rabitqlib/core/rotator.hpp"
#include "rabitqlib/index/detail/hnsw_search_layers.hpp"
#include "rabitqlib/index/format_error.hpp"
#include "rabitqlib/index/hnsw/hnsw.hpp"
#include "rabitqlib/index/types.hpp"
#include "rabitqlib/utils/memory.hpp"
#include "search_buffer.hpp"

namespace rabitqlib::hnsw {

// The unversioned layout of releases up to 0.8.
void HierarchicalNSW::read_legacy(std::ifstream& input) {
    auto invalid_file = []() -> void {
        throw FormatError("HNSW index file is invalid or truncated");
    };
    auto read_header = [&](auto& value) {
        input.read(reinterpret_cast<char*>(&value), sizeof(value));
        if (!input) {
            invalid_file();
        }
    };
    auto checked_product = [&](size_t left, size_t right) {
        if (right != 0 && left > std::numeric_limits<size_t>::max() / right) {
            invalid_file();
        }
        return left * right;
    };

    size_t element_count = 0;
    PID label_offset = 0;
    read_header(max_elements_);
    read_header(element_count);
    read_header(dim_);
    read_header(padded_dim_);
    read_header(num_clusters_);
    read_header(ex_bits_);
    MetricType stored_metric = METRIC_L2;
    read_header(stored_metric);
    metric_ = index_detail::StoredMetric::from_kernel(stored_metric);
    read_header(bin_data_bytes_);
    read_header(ex_data_bytes_);
    read_header(level0_links_bytes_);
    read_header(bin_data_offset_);
    read_header(ex_data_offset_);
    read_header(label_offset);
    label_offset_ = label_offset;
    read_header(level0_record_bytes_);
    read_header(upper_layer_links_bytes_);
    read_header(max_level_);
    read_header(entry_point_id_);
    read_header(M_);
    read_header(upper_layer_max_degree_);
    read_header(base_layer_max_degree_);
    read_header(level_multiplier_);
    read_header(ef_construction_);

    if (max_elements_ == 0 || max_elements_ > buffer::kSearchBufferMaxPointCount ||
        element_count > max_elements_ ||
        num_clusters_ > buffer::kSearchBufferMaxPointCount ||
        (element_count != 0 && num_clusters_ == 0) ||
        !supported_dim(RotatorType::FhtKacRotator, dim_) || padded_dim_ < dim_ ||
        padded_dim_ % 32 != 0 || padded_dim_ > rotator_impl::FhtKacRotator::kMaxDim ||
        ex_bits_ > 8 || (metric_.kernel() != METRIC_L2 && metric_.kernel() != METRIC_IP) ||
        M_ < 2 || M_ > kMaxM || upper_layer_max_degree_ != M_ ||
        base_layer_max_degree_ != 2 * M_ || ef_construction_ < M_ ||
        (element_count == 0 && (max_level_ != -1 || entry_point_id_ != kPidMax)) ||
        (element_count != 0 && (max_level_ < 0 || entry_point_id_ >= element_count))) {
        invalid_file();
    }

    // The stored layout must be the one the validated parameters derive.
    const auto stored_layout = record_layout();
    set_record_layout();
    if (record_layout() != stored_layout || !std::isfinite(level_multiplier_) ||
        level_multiplier_ <= 0.0) {
        invalid_file();
    }

    const size_t centroids_bytes =
        checked_product(checked_product(num_clusters_, padded_dim_), sizeof(float));
    const size_t data_capacity_bytes = checked_product(max_elements_, level0_record_bytes_);
    const size_t data_bytes = checked_product(element_count, level0_record_bytes_);
    // Validate pointer-table capacity before allocating it.
    (void)checked_product(max_elements_, sizeof(LinkStorage));
    const size_t link_headers_bytes = checked_product(element_count, sizeof(uint32_t));
    rotator_ = rotator_impl::make_rotator_for_loading(
        dim_, RotatorType::FhtKacRotator, padded_dim_
    );
    const size_t rotator_bytes = rotator_->dump_bytes();

    const auto payload_start = input.tellg();
    input.seekg(0, std::ios::end);
    const auto payload_end = input.tellg();
    if (!input || payload_start < 0 || payload_end < payload_start) {
        invalid_file();
    }
    size_t remaining = static_cast<size_t>(payload_end - payload_start);
    input.seekg(payload_start);
    if (centroids_bytes > remaining || data_bytes > remaining - centroids_bytes ||
        link_headers_bytes > remaining - centroids_bytes - data_bytes ||
        rotator_bytes > remaining - centroids_bytes - data_bytes - link_headers_bytes) {
        invalid_file();
    }
    auto read_payload = [&](char* destination, size_t bytes) {
        if (bytes > remaining ||
            bytes > static_cast<size_t>(std::numeric_limits<std::streamsize>::max())) {
            invalid_file();
        }
        if (bytes != 0) {
            input.read(destination, static_cast<std::streamsize>(bytes));
            if (!input) {
                invalid_file();
            }
        }
        remaining -= bytes;
    };

    if (centroids_bytes != 0) {
        centroids_memory_.reset(memory::huge_page_allocate<char>(centroids_bytes));
        read_payload(centroids_memory_.get(), centroids_bytes);
    }
    data_level0_memory_.reset(memory::huge_page_allocate<char>(data_capacity_bytes));
    read_payload(data_level0_memory_.get(), data_bytes);

    element_levels_ = std::vector<int>(max_elements_);
    link_list_locks_ = std::vector<std::mutex>(max_elements_);
    link_lists_.reserve(max_elements_);
    link_lists_.resize(element_count);
    for (size_t i = 0; i < element_count; ++i) {
        uint32_t link_list_bytes = 0;
        read_payload(reinterpret_cast<char*>(&link_list_bytes), sizeof(link_list_bytes));
        if (link_list_bytes != 0) {
            if (link_list_bytes % upper_layer_links_bytes_ != 0 ||
                link_list_bytes / upper_layer_links_bytes_ >
                    static_cast<size_t>(max_level_) ||
                link_list_bytes > remaining) {
                invalid_file();
            }
            link_lists_[i].reset(static_cast<char*>(std::malloc(link_list_bytes)));
            if (link_lists_[i] == nullptr) {
                throw std::bad_alloc();
            }
            element_levels_[i] =
                static_cast<int>(link_list_bytes / upper_layer_links_bytes_);
        }
        num_stored_points_ = i + 1;
        if (link_list_bytes != 0) {
            read_payload(link_lists_[i].get(), link_list_bytes);
        }
    }
    validate_graph();
    move_points_to_labels();

    if (rotator_bytes > remaining) {
        invalid_file();
    }
    rotator_->load(input);
    if (!input) {
        invalid_file();
    }
    remaining -= rotator_bytes;
    if (remaining != 0) {
        invalid_file();
    }
}

}  // namespace rabitqlib::hnsw
