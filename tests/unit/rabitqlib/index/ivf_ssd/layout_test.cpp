#include "ivf_ssd/layout.hpp"

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace rabitqlib::ivf_ssd::detail {
namespace {

struct GeometryCase {
    size_t dim;
    size_t padded_dim;
    size_t nbits;
    size_t mem_dim;
    std::optional<RawType> raw_type;
    size_t ssd_dim;
    size_t ex_bits;
    size_t record_bytes;
    size_t records_per_read;
    size_t pages_per_read;
    size_t batch_bytes;
    uint32_t code_bits;
};

TEST(IvfSsdLayoutTest, GeometryMatchesTheRecordFormulas) {
    // A code record takes ssd_dim / 8 + padded_dim * ex_bits / 8 + 8 bytes.
    // A raw record holds padded_dim values. Each read spans ceil(record_bytes / 4096)
    // pages and holds max(1, 4096 / record_bytes) records. An in-memory block takes
    // 4 * mem_dim + 384 bytes.
    const std::vector<GeometryCase> cases = {
        {768, 768, 9, 768, std::nullopt, 0, 8, 776, 5, 1, 3456, 9},
        // Moving half the sign bits to disk reduces the page capacity from 5 to 4.
        {768, 768, 9, 384, std::nullopt, 384, 8, 824, 4, 1, 1920, 9},
        {1280, 1280, 32, 1280, RawType::Float32, 0, 0, 5120, 1, 2, 5504, 1},
        {1024, 1024, 32, 1024, RawType::Uint8, 0, 0, 1024, 4, 1, 4480, 1},
        // The last 28 uint8 values are padding.
        {100, 128, 32, 64, RawType::Uint8, 64, 0, 128, 32, 1, 640, 1},
        // Two bits with a suffix require 8 + 16 + 8 bytes.
        {128, 128, 2, 64, std::nullopt, 64, 1, 32, 128, 1, 640, 2},
        // The 504-byte suffix brings the record to 4608 bytes.
        {4096, 4096, 9, 64, std::nullopt, 4032, 8, 4608, 1, 2, 640, 9},
        // An exact fit still needs only one page.
        {4032, 4032, 9, 3584, std::nullopt, 448, 8, 4096, 1, 1, 14720, 9},
    };
    for (const GeometryCase& c : cases) {
        SCOPED_TRACE(
            "dim " + std::to_string(c.dim) + " nbits " + std::to_string(c.nbits) +
            " mem_dim " + std::to_string(c.mem_dim)
        );
        const Layout layout =
            make_layout(c.dim, c.padded_dim, c.nbits, c.mem_dim, c.raw_type);
        EXPECT_EQ(layout.dim, c.dim);
        EXPECT_EQ(layout.padded_dim, c.padded_dim);
        EXPECT_EQ(layout.mem_dim, c.mem_dim);
        EXPECT_EQ(layout.ssd_dim, c.ssd_dim);
        EXPECT_EQ(layout.nbits, c.nbits);
        EXPECT_EQ(layout.ex_bits, c.ex_bits);
        EXPECT_EQ(layout.raw_type, c.raw_type);
        EXPECT_EQ(layout.record_bytes, c.record_bytes);
        EXPECT_EQ(layout.records_per_read, c.records_per_read);
        EXPECT_EQ(layout.pages_per_read, c.pages_per_read);
        EXPECT_EQ(layout.read_bytes, 4096 * c.pages_per_read);
        EXPECT_EQ(layout.batch_bytes, c.batch_bytes);
        EXPECT_EQ(layout.code_bits(), c.code_bits);
        EXPECT_EQ(layout.raw(), c.raw_type.has_value());
    }
    EXPECT_EQ(
        make_layout(64, 64, 32, 64, RawType::Float32).raw_element_bytes(), sizeof(float)
    );
    EXPECT_EQ(make_layout(64, 64, 32, 64, RawType::Uint8).raw_element_bytes(), 1U);
    // The raw type matters only for raw vectors.
    EXPECT_FALSE(make_layout(64, 64, 9, 64, RawType::Uint8).raw());
}

TEST(IvfSsdLayoutTest, FirstPagesAndFileSize) {
    // 776-byte records, 5 to a page; clusters start on fresh pages, empty ones take none.
    const Layout layout = make_layout(768, 768, 9, 768, std::nullopt);
    const std::array<uint64_t, 6> sizes = {7, 0, 5, 11, 0, 33};
    const ClusterTable table = make_cluster_table(layout, sizes.data(), sizes.size());
    EXPECT_EQ(table.num_clusters(), sizes.size());
    EXPECT_EQ(table.sizes, std::vector<uint64_t>(sizes.begin(), sizes.end()));
    EXPECT_EQ(table.first_pages, (std::vector<uint64_t>{0, 2, 2, 3, 6, 6}));
    EXPECT_EQ(table.data_pages, 13U);
    EXPECT_EQ(companion_bytes(table), 4096U * 14);
    // ceil(n / 32) blocks of 3456 bytes.
    EXPECT_EQ(
        table.code_offsets, (std::vector<uint64_t>{0, 3456, 3456, 6912, 10368, 10368})
    );
    EXPECT_EQ(table.code_bytes, 3456U * 5);
    EXPECT_EQ(table.id_offsets, (std::vector<uint64_t>{0, 7, 7, 12, 23, 23}));
    EXPECT_EQ(table.num_points, 56U);

    EXPECT_EQ(page_offset(0), 4096U);
    EXPECT_EQ(page_offset(12), 4096U * 13);
    EXPECT_EQ(num_blocks(0), 0U);
    EXPECT_EQ(num_blocks(32), 1U);
    EXPECT_EQ(num_blocks(33), 2U);

    // Two-page read units hold one record each.
    const Layout wide = make_layout(1280, 1280, 32, 1280, RawType::Float32);
    const std::array<uint64_t, 3> wide_sizes = {3, 0, 2};
    const ClusterTable wide_table =
        make_cluster_table(wide, wide_sizes.data(), wide_sizes.size());
    EXPECT_EQ(wide_table.first_pages, (std::vector<uint64_t>{0, 6, 6}));
    EXPECT_EQ(wide_table.data_pages, 10U);
}

TEST(IvfSsdLayoutTest, RejectsInvalidMemDim) {
    for (const size_t mem_dim : {size_t{0}, size_t{96}, size_t{832}}) {
        try {
            static_cast<void>(make_layout(768, 768, 9, mem_dim, std::nullopt));
            ADD_FAILURE() << "accepted mem_dim " << mem_dim;
        } catch (const std::invalid_argument& error) {
            EXPECT_STREQ(
                error.what(),
                "IVF-SSD mem_dim must be a multiple of 64 from 64 to the padded dimension"
            );
        }
    }
}

TEST(IvfSsdLayoutTest, CheckedArithmeticRejectsOverflow) {
    constexpr uint64_t kMax = std::numeric_limits<uint64_t>::max();
    EXPECT_EQ(checked_add(kMax - 1, 1), kMax);
    EXPECT_EQ(
        checked_mul(uint64_t{1} << 32, (uint64_t{1} << 32) - 1),
        kMax - ((uint64_t{1} << 32) - 1)
    );
    EXPECT_EQ(checked_mul(0, kMax), 0U);
    EXPECT_THROW(static_cast<void>(checked_add(kMax, 1)), std::length_error);
    EXPECT_THROW(
        static_cast<void>(checked_mul(uint64_t{1} << 32, uint64_t{1} << 32)),
        std::length_error
    );
    EXPECT_THROW(static_cast<void>(page_offset(kMax / 4096)), std::length_error);

    // Cluster sizes whose pages or point count do not fit 64 bits.
    const Layout layout = make_layout(768, 768, 9, 768, std::nullopt);
    const std::array<uint64_t, 2> sizes = {kMax / 2, kMax / 2 + 2};
    EXPECT_THROW(
        static_cast<void>(make_cluster_table(layout, sizes.data(), sizes.size())),
        std::length_error
    );
}

TEST(IvfSsdLayoutTest, FnvUsesTheSpecifiedBasis) {
    EXPECT_EQ(kFnvOffsetBasis, 1469598103934665603ULL);
    EXPECT_EQ(kFnvPrime, 1099511628211ULL);
    EXPECT_EQ(fnv1a(nullptr, 0), kFnvOffsetBasis);
    const unsigned char byte = 0x61;
    EXPECT_EQ(fnv1a(&byte, 1), (kFnvOffsetBasis ^ 0x61U) * kFnvPrime);

    // Hashing continues across calls, and integers hash as their little-endian bytes.
    const std::array<unsigned char, 12> bytes = {
        0x78, 0x56, 0x34, 0x12, 0xef, 0xcd, 0xab, 0x89, 0x67, 0x45, 0x23, 0x01};
    const uint64_t whole = fnv1a(bytes.data(), bytes.size());
    EXPECT_EQ(fnv1a(bytes.data() + 4, 8, fnv1a(bytes.data(), 4)), whole);
    EXPECT_EQ(
        fnv1a_u64(0x0123456789abcdefULL, fnv1a_u32(0x12345678U, kFnvOffsetBasis)), whole
    );
}

TEST(IvfSsdLayoutTest, IdWidthFollowsThePointCount) {
    EXPECT_EQ(id_bits_for(0), 32U);
    EXPECT_EQ(id_bits_for(uint64_t{1} << 32), 32U);
    EXPECT_EQ(id_bits_for((uint64_t{1} << 32) + 1), 64U);

    IdArray narrow(32, 3);
    EXPECT_EQ(narrow.bits(), 32U);
    EXPECT_EQ(narrow.size(), 3U);
    EXPECT_EQ(narrow.bytes(), 12U);
    narrow.set(2, 0xFFFFFFFFU);
    EXPECT_EQ(narrow.get(0), 0U);
    EXPECT_EQ(narrow.get(2), 0xFFFFFFFFU);
    EXPECT_EQ(narrow.data<uint32_t>()[2], 0xFFFFFFFFU);
    EXPECT_EQ(
        static_cast<const void*>(narrow.byte_data()),
        static_cast<const void*>(narrow.data<uint32_t>())
    );

    IdArray wide(64, 2);
    wide.set(1, uint64_t{1} << 40);
    EXPECT_EQ(wide.bytes(), 16U);
    EXPECT_EQ(wide.get(1), uint64_t{1} << 40);
    EXPECT_EQ(wide.data<uint64_t>()[1], uint64_t{1} << 40);

    EXPECT_EQ(IdArray().size(), 0U);
}

}  // namespace
}  // namespace rabitqlib::ivf_ssd::detail
