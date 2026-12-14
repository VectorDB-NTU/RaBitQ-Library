#include "blob.hpp"

#include <array>
#include <cstring>
#include <stdexcept>
#include <string>

#include "crc32.hpp"

namespace rabitqlib::detail {
namespace {

constexpr std::array<uint32_t, 256> make_crc_table() {
    std::array<uint32_t, 256> table{};
    for (uint32_t i = 0; i < 256; ++i) {
        uint32_t value = i;
        for (int bit = 0; bit < 8; ++bit) {
            value = (value & 1U) != 0 ? 0xEDB88320U ^ (value >> 1) : value >> 1;
        }
        table[i] = value;
    }
    return table;
}

constexpr std::array<uint32_t, 256> kCrcTable = make_crc_table();

// The blob checksum: the whole blob with its crc32 field taken as zero.
uint32_t blob_checksum(const uint8_t* blob, size_t size) {
    constexpr std::array<uint8_t, 4> kZero{};
    uint32_t crc = crc32(blob, kBlobChecksumOffset);
    crc = crc32(kZero.data(), kZero.size(), crc);
    return crc32(blob + kBlobChecksumOffset + 4, size - kBlobChecksumOffset - 4, crc);
}

// The traits of `rotator`, whose dimensions the format must allow.
const RotatorTraits& checked_traits(const Rotator<float>& rotator) {
    const RotatorTraits* traits = find_rotator_traits(rotator.type());
    if (traits == nullptr) {
        throw std::invalid_argument("rotator has an unknown type");
    }
    check_rotator_blob_dimensions(*traits, rotator.dim(), rotator.padded_dim());
    return *traits;
}

// Requires dimensions the format allows, whose body size fits.
size_t body_bytes(const RotatorTraits& traits, size_t dim, size_t padded_dim) {
    return rotator_body_bytes(traits, sizeof(float), dim, padded_dim).value();
}

}  // namespace

uint32_t crc32(const void* data, size_t size, uint32_t crc) {
    const auto* bytes = static_cast<const uint8_t*>(data);
    crc = ~crc;
    for (size_t i = 0; i < size; ++i) {
        crc = kCrcTable[(crc ^ bytes[i]) & 0xFFU] ^ (crc >> 8);
    }
    return ~crc;
}

size_t rotator_blob_bytes(const Rotator<float>& rotator) {
    return kRotatorBlobHeaderBytes +
           body_bytes(checked_traits(rotator), rotator.dim(), rotator.padded_dim());
}

void encode_rotator_blob(
    const Rotator<float>& rotator, std::optional<uint32_t> seed, uint8_t* out
) {
    const RotatorTraits& traits = checked_traits(rotator);
    const size_t dim = rotator.dim();
    const size_t padded_dim = rotator.padded_dim();
    const size_t body = body_bytes(traits, dim, padded_dim);
    if (rotator.dump_bytes() != body) {
        throw std::invalid_argument("rotator does not match its type and dimensions");
    }
    const size_t size = kRotatorBlobHeaderBytes + body;
    std::memset(out, 0, kRotatorBlobHeaderBytes);
    std::memcpy(out, kBlobMagic.data(), kBlobMagic.size());
    put_u32(out + kBlobKindOffset, kRotatorBlobKind);
    put_u32(out + kBlobVersionOffset, kRotatorBlobVersion);
    put_u32(out + kBlobHeaderBytesOffset, static_cast<uint32_t>(kRotatorBlobHeaderBytes));
    put_u32(out + kBlobFlagsOffset, seed.has_value() ? kBlobSeedKnown : 0);
    put_u64(out + kBlobBodyBytesOffset, body);
    put_u32(out + kRotatorBlobMethodOffset, traits.blob_method);
    put_u32(out + kRotatorBlobScalarOffset, kBlobScalarFloat32);
    put_u32(out + kRotatorBlobDimOffset, static_cast<uint32_t>(dim));
    put_u32(out + kRotatorBlobPaddedDimOffset, static_cast<uint32_t>(padded_dim));
    put_u32(out + kRotatorBlobSeedOffset, seed.value_or(0));
    rotator.save(reinterpret_cast<char*>(out + kRotatorBlobHeaderBytes));
    put_u32(out + kBlobChecksumOffset, blob_checksum(out, size));
}

DecodedRotator decode_rotator_blob(const uint8_t* data, size_t size) {
    if (size < kBlobCommonHeaderBytes) {
        throw std::invalid_argument("data is too short for a rabitqlib blob");
    }
    if (std::memcmp(data, kBlobMagic.data(), kBlobMagic.size()) != 0) {
        throw std::invalid_argument("data is not a rabitqlib blob (bad magic)");
    }
    const uint32_t kind = get_u32(data + kBlobKindOffset);
    if (kind != kRotatorBlobKind) {
        throw std::invalid_argument(
            "data is not a rotator blob; got kind " + std::to_string(kind)
        );
    }
    const uint32_t version = get_u32(data + kBlobVersionOffset);
    if (version != kRotatorBlobVersion) {
        throw std::invalid_argument(
            "data has unsupported rotator format version " + std::to_string(version) +
            "; this release reads version " + std::to_string(kRotatorBlobVersion)
        );
    }
    if (get_u32(data + kBlobHeaderBytesOffset) != kRotatorBlobHeaderBytes) {
        throw std::invalid_argument(
            "data has an invalid header size for rotator version 1"
        );
    }
    const uint64_t body = get_u64(data + kBlobBodyBytesOffset);
    if (size < kRotatorBlobHeaderBytes || body != size - kRotatorBlobHeaderBytes) {
        throw std::invalid_argument(
            "data length does not match its header (truncated or padded)"
        );
    }
    if (get_u32(data + kBlobChecksumOffset) != blob_checksum(data, size)) {
        throw std::invalid_argument("data checksum mismatch (corrupt blob)");
    }
    const uint32_t flags = get_u32(data + kBlobFlagsOffset);
    if ((flags & ~kBlobSeedKnown) != 0) {
        throw std::invalid_argument("data has unknown flags");
    }
    if (get_u32(data + kBlobReservedOffset) != 0 ||
        get_u32(data + kRotatorBlobReservedOffset) != 0) {
        throw std::invalid_argument("data has non-zero reserved fields");
    }
    const uint32_t method = get_u32(data + kRotatorBlobMethodOffset);
    const RotatorTraits* traits = find_rotator_traits_by_blob_method(method);
    if (traits == nullptr) {
        throw std::invalid_argument(
            "data has an unknown rotator method " + std::to_string(method)
        );
    }
    const uint32_t scalar = get_u32(data + kRotatorBlobScalarOffset);
    if (scalar == kBlobScalarFloat64) {
        throw std::invalid_argument(
            "data stores a float64 rotator, which version 1 cannot load"
        );
    }
    if (scalar != kBlobScalarFloat32) {
        throw std::invalid_argument(
            "data has an unknown scalar type " + std::to_string(scalar)
        );
    }

    DecodedRotator result;
    const size_t dim = get_u32(data + kRotatorBlobDimOffset);
    const size_t padded_dim = get_u32(data + kRotatorBlobPaddedDimOffset);
    try {
        check_rotator_blob_dimensions(*traits, dim, padded_dim);
    } catch (const std::invalid_argument& error) {
        throw std::invalid_argument(
            std::string("data has invalid rotator dimensions: ") + error.what()
        );
    }
    const uint32_t seed = get_u32(data + kRotatorBlobSeedOffset);
    if ((flags & kBlobSeedKnown) != 0) {
        result.seed = seed;
    } else if (seed != 0) {
        throw std::invalid_argument("data has a seed without the seed_known flag");
    }
    if (body != body_bytes(*traits, dim, padded_dim)) {
        throw std::invalid_argument("data body size does not match the rotator parameters");
    }
    result.rotator = rotator_impl::make_rotator_for_loading(dim, traits->type, padded_dim);
    result.rotator->load(reinterpret_cast<const char*>(data + kRotatorBlobHeaderBytes));
    return result;
}

}  // namespace rabitqlib::detail
