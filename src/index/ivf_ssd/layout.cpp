#include "layout.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>

#include "rabitqlib/core/data_layout.hpp"
#include "rabitqlib/fastscan/data_layout.hpp"
#include "rabitqlib/fastscan/pack_codes.hpp"
#include "rabitqlib/utils/tools.hpp"

namespace rabitqlib::ivf_ssd::detail {

size_t Layout::raw_element_bytes() const {
    return *raw_type == RawType::Uint8 ? sizeof(uint8_t) : sizeof(float);
}

uint32_t Layout::code_bits() const { return raw() ? 1 : static_cast<uint32_t>(nbits); }

Layout make_layout(
    size_t dim,
    size_t padded_dim,
    size_t nbits,
    size_t mem_dim,
    std::optional<RawType> raw_type
) {
    assert(dim != 0 && padded_dim >= dim && padded_dim % 64 == 0);
    const bool raw = nbits == 32;
    assert(raw || (nbits >= 2 && nbits <= 9));
    if (mem_dim < 64 || mem_dim > padded_dim || mem_dim % 64 != 0) {
        throw std::invalid_argument(
            "IVF-SSD mem_dim must be a multiple of 64 from 64 to the padded dimension"
        );
    }

    Layout layout;
    layout.dim = dim;
    layout.padded_dim = padded_dim;
    layout.mem_dim = mem_dim;
    layout.ssd_dim = padded_dim - mem_dim;
    layout.nbits = nbits;
    layout.ex_bits = raw ? 0 : nbits - 1;
    if (raw) {
        layout.raw_type = raw_type;
        layout.record_bytes =
            static_cast<size_t>(checked_mul(padded_dim, layout.raw_element_bytes()));
    } else {
        layout.record_bytes =
            layout.ssd_dim / 8 + ExDataMap<float>::data_bytes(padded_dim, layout.ex_bits);
    }
    layout.records_per_read = std::max<size_t>(1, kPageBytes / layout.record_bytes);
    layout.pages_per_read = div_round_up(layout.record_bytes, kPageBytes);
    layout.read_bytes = kPageBytes * layout.pages_per_read;
    layout.batch_bytes = BatchDataMap<float>::data_bytes(mem_dim);
    return layout;
}

uint64_t num_blocks(uint64_t num_points) {
    return div_round_up(num_points, fastscan::kBatchSize);
}

ClusterTable make_cluster_table(
    const Layout& layout, const uint64_t* sizes, size_t num_clusters
) {
    ClusterTable table;
    table.sizes.assign(sizes, sizes + num_clusters);
    table.first_pages.resize(num_clusters);
    table.code_offsets.resize(num_clusters);
    table.id_offsets.resize(num_clusters);
    uint64_t pages = 0;
    uint64_t code_bytes = 0;
    uint64_t num_points = 0;
    for (size_t cluster = 0; cluster < num_clusters; ++cluster) {
        const uint64_t size = sizes[cluster];
        table.first_pages[cluster] = pages;
        table.code_offsets[cluster] = code_bytes;
        table.id_offsets[cluster] = num_points;
        const uint64_t units = div_round_up(size, layout.records_per_read);
        pages = checked_add(pages, checked_mul(units, layout.pages_per_read));
        code_bytes =
            checked_add(code_bytes, checked_mul(num_blocks(size), layout.batch_bytes));
        num_points = checked_add(num_points, size);
    }
    table.num_points = num_points;
    table.code_bytes = code_bytes;
    table.data_pages = pages;
    // Every page offset of the table, the companion's end included, fits 64 bits.
    static_cast<void>(page_offset(pages));
    return table;
}

uint64_t page_offset(uint64_t page) {
    return checked_mul(checked_add(page, 1), kPageBytes);
}

uint64_t companion_bytes(const ClusterTable& clusters) {
    return page_offset(clusters.data_pages);
}

uint64_t checked_add(uint64_t a, uint64_t b) {
    if (a > std::numeric_limits<uint64_t>::max() - b) {
        throw std::length_error("IVF-SSD size exceeds 64 bits");
    }
    return a + b;
}

uint64_t checked_mul(uint64_t a, uint64_t b) {
    if (b != 0 && a > std::numeric_limits<uint64_t>::max() / b) {
        throw std::length_error("IVF-SSD size exceeds 64 bits");
    }
    return a * b;
}

uint64_t fnv1a(const void* data, size_t size, uint64_t hash) {
    const auto* bytes = static_cast<const unsigned char*>(data);
    for (size_t i = 0; i < size; ++i) {
        hash ^= static_cast<uint64_t>(bytes[i]);
        hash *= kFnvPrime;
    }
    return hash;
}

uint64_t fnv1a_u32(uint32_t value, uint64_t hash) {
    std::array<unsigned char, sizeof(value)> bytes{};
    for (size_t i = 0; i < bytes.size(); ++i) {
        bytes[i] = static_cast<unsigned char>(value >> (8 * i));
    }
    return fnv1a(bytes.data(), bytes.size(), hash);
}

uint64_t fnv1a_u64(uint64_t value, uint64_t hash) {
    std::array<unsigned char, sizeof(value)> bytes{};
    for (size_t i = 0; i < bytes.size(); ++i) {
        bytes[i] = static_cast<unsigned char>(value >> (8 * i));
    }
    return fnv1a(bytes.data(), bytes.size(), hash);
}

unsigned id_bits_for(uint64_t num_points) {
    return num_points <= (uint64_t{1} << 32) ? 32 : 64;
}

IdArray::IdArray(unsigned bits, size_t num_ids) : bits_(bits) {
    assert(bits == 32 || bits == 64);
    if (bits == 32) {
        narrow_.assign(num_ids, 0);
    } else {
        wide_.assign(num_ids, 0);
    }
}

const char* IdArray::byte_data() const {
    return bits_ == 32 ? reinterpret_cast<const char*>(narrow_.data())
                       : reinterpret_cast<const char*>(wide_.data());
}

char* IdArray::byte_data() {
    return bits_ == 32 ? reinterpret_cast<char*>(narrow_.data())
                       : reinterpret_cast<char*>(wide_.data());
}

}  // namespace rabitqlib::ivf_ssd::detail
