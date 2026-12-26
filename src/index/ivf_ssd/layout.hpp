#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <type_traits>
#include <vector>

#include "rabitqlib/index/ivf_ssd/types.hpp"
#include "rabitqlib/utils/memory.hpp"

// Shared record and page layout for IVF-SSD. See docs/formats.md for the file format.
namespace rabitqlib::ivf_ssd::detail {

// Data page p follows the header at byte kPageBytes * (1 + p).
inline constexpr size_t kPageBytes = 4096;
// Each worker owns one buffer per possible in-flight read.
inline constexpr size_t kMaxReadsInFlight = 200;
// Target number of pages per write chunk.
inline constexpr size_t kWriteChunkPages = 1024;
// Each search worker starts with this many page slots and doubles them as needed.
inline constexpr size_t kInitialPageSlots = kMaxReadsInFlight + 1;
// Maximum number of buckets for records collected by add.
inline constexpr size_t kMaxBuckets = 4096;
// Cluster count limit in the IVF-SSD file format (docs/formats.md).
inline constexpr uint64_t kMaxClusters = uint64_t{1} << 31;

inline bool valid_routing(Routing routing) {
    return routing == Routing::Flat || routing == Routing::HNSW || routing == Routing::IRQ;
}

using ByteStorage = std::vector<char, memory::AlignedAllocator<char, 64, true>>;
using FloatStorage = std::vector<float, memory::AlignedAllocator<float, 64, true>>;

enum class RawType : uint32_t { Float32 = 1, Uint8 = 2 };

// A companion record holds the remaining sign bits, the extra-bit code and its two
// factors, or a zero-padded raw vector. A read unit holds one or more whole records
// and can span several pages.
struct Layout {
    size_t dim = 0;                   // original dimension
    size_t padded_dim = 0;            // rotated dimension, a multiple of 64
    size_t mem_dim = 0;               // leading rotated dimensions kept in memory
    size_t ssd_dim = 0;               // padded_dim - mem_dim
    size_t nbits = 0;                 // 2-9, or 32 for raw vectors
    size_t ex_bits = 0;               // nbits - 1; 0 for raw vectors
    std::optional<RawType> raw_type;  // element type of raw vectors; none for codes
    size_t record_bytes = 0;
    size_t records_per_read = 0;
    size_t pages_per_read = 0;
    size_t read_bytes = 0;   // kPageBytes * pages_per_read
    size_t batch_bytes = 0;  // one FastScan block of 32 points over mem_dim

    [[nodiscard]] bool raw() const { return raw_type.has_value(); }
    // 4 for float32 and 1 for uint8 raw vectors; requires raw().
    [[nodiscard]] size_t raw_element_bytes() const;
    // The code_bits header field: nbits, or 1 for raw vectors.
    [[nodiscard]] uint32_t code_bits() const;
};

// Throws std::invalid_argument unless mem_dim is a multiple of 64 from 64 to padded_dim.
// nbits 32 requires raw_type; other values ignore it.
Layout make_layout(
    size_t dim,
    size_t padded_dim,
    size_t nbits,
    size_t mem_dim,
    std::optional<RawType> raw_type
);

// Cluster offsets count bytes for codes, elements for IDs and data pages for the
// companion. Each cluster starts on a read-unit boundary.
struct ClusterTable {
    std::vector<uint64_t> sizes;
    std::vector<uint64_t> first_pages;
    std::vector<uint64_t> code_offsets;
    std::vector<uint64_t> id_offsets;
    uint64_t num_points = 0;
    uint64_t code_bytes = 0;  // bytes of all FastScan blocks
    // Pages of all read units, without the header page.
    uint64_t data_pages = 0;

    [[nodiscard]] size_t num_clusters() const { return sizes.size(); }
};

// Throws std::length_error when a total does not fit 64 bits.
ClusterTable make_cluster_table(
    const Layout& layout, const uint64_t* sizes, size_t num_clusters
);

// ceil(num_points / 32).
[[nodiscard]] uint64_t num_blocks(uint64_t num_points);

// Byte offset of a data page in the companion.
[[nodiscard]] uint64_t page_offset(uint64_t page);

// Size of the companion file, header page included.
[[nodiscard]] uint64_t companion_bytes(const ClusterTable& clusters);

// Throw std::length_error on overflow.
[[nodiscard]] uint64_t checked_add(uint64_t a, uint64_t b);
[[nodiscard]] uint64_t checked_mul(uint64_t a, uint64_t b);

// Use the IVF-SSD offset basis specified in docs/formats.md.
inline constexpr uint64_t kFnvOffsetBasis = 1469598103934665603ULL;
inline constexpr uint64_t kFnvPrime = 1099511628211ULL;
[[nodiscard]] uint64_t fnv1a(
    const void* data, size_t size, uint64_t hash = kFnvOffsetBasis
);
// Hash the little-endian bytes of `value`.
[[nodiscard]] uint64_t fnv1a_u32(uint32_t value, uint64_t hash);
[[nodiscard]] uint64_t fnv1a_u64(uint64_t value, uint64_t hash);

// Up to 2^32 points fit in 32-bit IDs because IDs start at zero.
[[nodiscard]] unsigned id_bits_for(uint64_t num_points);

// Point IDs in stored order, 32 or 64 bits each.
class IdArray {
   public:
    IdArray() = default;
    // num_ids zero IDs of `bits` bits, 32 or 64.
    IdArray(unsigned bits, size_t num_ids);

    [[nodiscard]] unsigned bits() const { return bits_; }
    [[nodiscard]] size_t size() const {
        return bits_ == 32 ? narrow_.size() : wide_.size();
    }
    [[nodiscard]] size_t bytes() const { return size() * (bits_ / 8); }

    [[nodiscard]] uint64_t get(size_t index) const {
        return bits_ == 32 ? narrow_[index] : wide_[index];
    }
    // The ID must fit bits().
    void set(size_t index, uint64_t id) {
        if (bits_ == 32) {
            narrow_[index] = static_cast<uint32_t>(id);
        } else {
            wide_[index] = id;
        }
    }

    // IdT must match bits().
    template <class IdT>
    [[nodiscard]] const IdT* data() const {
        static_assert(std::is_same_v<IdT, uint32_t> || std::is_same_v<IdT, uint64_t>);
        if constexpr (std::is_same_v<IdT, uint32_t>) {
            return narrow_.data();
        } else {
            return wide_.data();
        }
    }

    // The IDs as files store them, little-endian.
    [[nodiscard]] const char* byte_data() const;
    [[nodiscard]] char* byte_data();

   private:
    unsigned bits_ = 32;
    std::vector<uint32_t> narrow_;  // bits_ == 32
    std::vector<uint64_t> wide_;    // bits_ == 64
};

}  // namespace rabitqlib::ivf_ssd::detail
