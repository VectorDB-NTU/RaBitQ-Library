#pragma once

#include <cstddef>
#include <cstdint>

#include "rabitqlib/core/api.hpp"  // v1::Factors

namespace rabitqlib::quant::provisional {

// Provisional FastScan building blocks for rabitqlib.quant, with the same terms as
// core/provisional/quantize.hpp: any minor release may change or remove them, and they
// are not part of the stable quant::v1 API.

/**
 * FastScan blocks (version 1 in docs/formats.md, the BatchDataMap<float> layout) from
 * sign bitsets and their factors: vectors 32b to 32b + 31 go to block b, and in the
 * last block the lanes past num_points have zero codes and zero factors.
 *
 * Each bitset row is the packed-codes version 1 layout at nbits = 1, as
 * rabitqlib.quant.pack_codes writes it: dim / 8 bytes, bits LSB-first within each byte.
 * This is not the bit order of quant::v1's SplitPacked sign codes. Factors are copied as
 * given.
 *
 * Requires dim to be a positive multiple of 32, bitsets to hold num_points contiguous
 * rows, factors num_points records and blocks ceil(num_points / 32) *
 * BatchDataMap<float>::data_bytes(dim) bytes that overlap neither input. Throws before
 * writing anything: std::invalid_argument for another dim, std::length_error when a
 * block's size exceeds size_t. Allocates temporary storage for one block's sign codes.
 */
void pack_fastscan_blocks(
    const uint8_t* bitsets,
    const v1::Factors* factors,
    size_t num_points,
    size_t dim,
    uint8_t* blocks
);

}  // namespace rabitqlib::quant::provisional
