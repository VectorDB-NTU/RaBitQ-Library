#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>

#include "rabitqlib/core/rotator.hpp"
#include "rotator_traits.hpp"  // IWYU pragma: export (blob layout)

// The self-describing blobs of docs/formats.md ("Blobs"), for C++ readers and writers
// such as index files; an implementation detail, not installed. rabitqlib.quant keeps
// its own rotator blob code, which uses zlib's faster checksum, and shares this
// layout through rotator_traits.hpp; both are tested against the same golden files.
namespace rabitqlib::detail {

// The size of the rotator blob of `rotator`.
size_t rotator_blob_bytes(const Rotator<float>& rotator);

// Write the blob of `rotator` to `out`, which holds rotator_blob_bytes(rotator) bytes.
// Dimensions the format does not allow raise std::invalid_argument.
void encode_rotator_blob(
    const Rotator<float>& rotator, std::optional<uint32_t> seed, uint8_t* out
);

struct DecodedRotator {
    std::optional<uint32_t> seed;
    std::unique_ptr<Rotator<float>> rotator;
};

// Validate and decode a rotator blob of `size` bytes. Invalid data raises
// std::invalid_argument with the messages rabitqlib.quant uses, which start with "data".
DecodedRotator decode_rotator_blob(const uint8_t* data, size_t size);

}  // namespace rabitqlib::detail
