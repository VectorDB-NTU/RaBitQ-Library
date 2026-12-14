#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>

#include "rabitqlib/core/rotator.hpp"
#include "rabitqlib/core/types.hpp"

// Everything the library knows about each RotatorType, and the layout of rotator blobs
// (docs/formats.md, "Blobs"). Shared by the rotators (rotator.cpp), the C++ blob codec
// (blob.cpp), the index readers and rabitqlib.quant's own codec (quant_bindings.cpp,
// which keeps zlib's checksum). Not installed.
namespace rabitqlib::detail {

// Create a rotator of one type: seeded when seed is set, otherwise with storage for a
// saved rotation. Defined in rotator.cpp.
std::unique_ptr<Rotator<float>> make_matrix_rotator_float(
    size_t dim, size_t padded_dim, std::optional<uint32_t> seed
);
std::unique_ptr<Rotator<double>> make_matrix_rotator_double(
    size_t dim, size_t padded_dim, std::optional<uint32_t> seed
);
std::unique_ptr<Rotator<float>> make_fht_kac_rotator(
    size_t dim, size_t padded_dim, std::optional<uint32_t> seed
);
std::unique_ptr<Rotator<float>> make_fht_block_rotator(
    size_t dim, size_t padded_dim, std::optional<uint32_t> seed
);

struct RotatorTraits {
    RotatorType type;
    const char* class_name;    // in C++ messages
    const char* method_name;   // rabitqlib.quant's method name, also in blob messages
    const char* method_alias;  // another spelling rabitqlib.quant accepts, or nullptr
    uint32_t blob_method;      // the rotator blob's "method" field
    size_t min_dim;
    size_t max_dim;  // of the rotator; blobs also limit dim to kMaxBlobDim
    size_t padding;  // padded_dim is a multiple of this
    // FHT: the saved rotation holds this many rounds of sign bits, one per padded
    // coordinate. 0: it holds the dim x padded_dim matrix.
    size_t sign_rounds;
    std::unique_ptr<Rotator<float>> (*make_float)(
        size_t dim, size_t padded_dim, std::optional<uint32_t> seed
    );
    // nullptr when the type supports only float.
    std::unique_ptr<Rotator<double>> (*make_double)(
        size_t dim, size_t padded_dim, std::optional<uint32_t> seed
    );
};

// Indexed by RotatorType ordinal.
inline constexpr std::array<RotatorTraits, 3> kRotatorTraits{{
    {RotatorType::MatrixRotator,
     "MatrixRotator",
     "matrix",
     nullptr,
     2,
     1,
     std::numeric_limits<size_t>::max(),
     1,
     0,
     make_matrix_rotator_float,
     make_matrix_rotator_double},
    {RotatorType::FhtKacRotator,
     "FhtKacRotator",
     "fht_kac",
     "fht",
     1,
     64,
     rotator_impl::FhtKacRotator::kMaxDim,
     32,
     4,
     make_fht_kac_rotator,
     nullptr},
    {RotatorType::FhtBlockRotator,
     "FhtBlockRotator",
     "fht_block",
     nullptr,
     3,
     64,
     rotator_impl::FhtBlockRotator::kMaxDim,
     32,
     rotator_impl::FhtBlockRotator::kRounds,
     make_fht_block_rotator,
     nullptr},
}};

static_assert(kRotatorTraits[0].type == RotatorType::MatrixRotator);
static_assert(kRotatorTraits[1].type == RotatorType::FhtKacRotator);
static_assert(kRotatorTraits[2].type == RotatorType::FhtBlockRotator);

// nullptr for a value that is not a RotatorType.
constexpr const RotatorTraits* find_rotator_traits(RotatorType type) {
    const auto index = static_cast<size_t>(type);
    return index < kRotatorTraits.size() ? &kRotatorTraits[index] : nullptr;
}

constexpr const RotatorTraits* find_rotator_traits_by_blob_method(uint32_t method) {
    for (const RotatorTraits& traits : kRotatorTraits) {
        if (traits.blob_method == method) {
            return &traits;
        }
    }
    return nullptr;
}

// Accepts the method name or its alias.
inline const RotatorTraits* find_rotator_traits_by_name(std::string_view name) {
    for (const RotatorTraits& traits : kRotatorTraits) {
        if (name == traits.method_name ||
            (traits.method_alias != nullptr && name == traits.method_alias)) {
            return &traits;
        }
    }
    return nullptr;
}

// The bytes save() writes for these dimensions, with scalar_bytes per matrix entry;
// std::nullopt when that does not fit in size_t.
constexpr std::optional<size_t> rotator_body_bytes(
    const RotatorTraits& traits, size_t scalar_bytes, size_t dim, size_t padded_dim
) {
    if (traits.sign_rounds != 0) {
        return traits.sign_rounds * (padded_dim / 8);
    }
    constexpr size_t kMax = std::numeric_limits<size_t>::max();
    if (dim != 0 && (scalar_bytes > kMax / dim || padded_dim > kMax / dim / scalar_bytes)) {
        return std::nullopt;
    }
    return scalar_bytes * dim * padded_dim;
}

// --- Rotator blobs ----------------------------------------------------------------

inline constexpr std::array<char, 8> kBlobMagic = {'R', 'A', 'B', 'Q', 'B', 'L', 'O', 'B'};
// The header fields every blob kind shares, little-endian.
inline constexpr size_t kBlobKindOffset = 8;
inline constexpr size_t kBlobVersionOffset = 12;
inline constexpr size_t kBlobHeaderBytesOffset = 16;
inline constexpr size_t kBlobFlagsOffset = 20;
inline constexpr size_t kBlobBodyBytesOffset = 24;
inline constexpr size_t kBlobChecksumOffset = 32;
inline constexpr size_t kBlobReservedOffset = 36;
inline constexpr size_t kBlobCommonHeaderBytes = 40;
// The rotator blob's own header fields.
inline constexpr size_t kRotatorBlobMethodOffset = 40;
inline constexpr size_t kRotatorBlobScalarOffset = 44;
inline constexpr size_t kRotatorBlobDimOffset = 48;
inline constexpr size_t kRotatorBlobPaddedDimOffset = 52;
inline constexpr size_t kRotatorBlobSeedOffset = 56;
inline constexpr size_t kRotatorBlobReservedOffset = 60;
inline constexpr size_t kRotatorBlobHeaderBytes = 64;

inline constexpr uint32_t kRotatorBlobKind = 1;
inline constexpr uint32_t kRotatorBlobVersion = 1;
inline constexpr uint32_t kBlobSeedKnown = 1;
inline constexpr uint32_t kBlobScalarFloat32 = 1;
inline constexpr uint32_t kBlobScalarFloat64 = 2;
// The blob format and every rotation method share the FHT limit.
inline constexpr size_t kMaxBlobDim = rotator_impl::FhtKacRotator::kMaxDim;
inline constexpr size_t kBlobPadding = 32;

inline void put_u32(uint8_t* out, uint32_t value) {
    for (size_t i = 0; i < 4; ++i) {
        out[i] = static_cast<uint8_t>(value >> (8 * i));
    }
}

inline void put_u64(uint8_t* out, uint64_t value) {
    for (size_t i = 0; i < 8; ++i) {
        out[i] = static_cast<uint8_t>(value >> (8 * i));
    }
}

inline uint32_t get_u32(const uint8_t* in) {
    uint32_t value = 0;
    for (size_t i = 0; i < 4; ++i) {
        value |= static_cast<uint32_t>(in[i]) << (8 * i);
    }
    return value;
}

inline uint64_t get_u64(const uint8_t* in) {
    uint64_t value = 0;
    for (size_t i = 0; i < 8; ++i) {
        value |= static_cast<uint64_t>(in[i]) << (8 * i);
    }
    return value;
}

// The dimensions a rotator blob may store, with rabitqlib.quant's messages.
inline void check_rotator_blob_dimensions(
    const RotatorTraits& traits, size_t dim, size_t padded_dim
) {
    if (dim == 0 || dim > kMaxBlobDim) {
        throw std::invalid_argument(
            "dim must be in [1, " + std::to_string(kMaxBlobDim) + "]; got " +
            std::to_string(dim)
        );
    }
    if (!supported_dim(traits.type, dim)) {
        throw std::invalid_argument(
            "dim must be at least " + std::to_string(traits.min_dim) + " for method '" +
            traits.method_name + "'; got " + std::to_string(dim)
        );
    }
    if (padded_dim % kBlobPadding != 0 || padded_dim < dim || padded_dim > kMaxBlobDim) {
        throw std::invalid_argument(
            "padded_dim must be a multiple of " + std::to_string(kBlobPadding) +
            " in [dim, " + std::to_string(kMaxBlobDim) + "]; got " +
            std::to_string(padded_dim)
        );
    }
}

}  // namespace rabitqlib::detail
