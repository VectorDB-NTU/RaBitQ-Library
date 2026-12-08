// The implementation is largely based on the implementation of Faiss.
// https://github.com/facebookresearch/faiss/wiki/Fast-accumulation-of-PQ-and-AQ-codes-(FastScan)

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

namespace rabitqlib::fastscan {

inline constexpr size_t kBatchSize = 32;  // number of vectors in each batch

// pack_codes and unpack_codes are compiled in src/fastscan/pack_codes.cpp.

// Interleave lanes 0..7 and 8..15 for the 16-bit SIMD accumulators. Internal linkage
// lets hot kernels address the table directly instead of through the GOT.
static constexpr std::array<int, 16> kPerm0 = {
    0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15};

/**
 * @brief Pack sign codes into 32-vector blocks, zero-filling missing tail lanes.
 * For each input byte column, output bytes j and j + 16 pair vectors kPerm0[j]
 * and kPerm0[j] + 16. The first output holds both inputs' high nibbles, the second
 * their low nibbles; the first vector always occupies the output's low nibble.
 *
 * @param padded_dim dimension of quantized data (i.e., quantization code)
 * @param quantization_code num_points rows of padded_dim / 8 compact sign-code bytes
 * @param num_points number of logical vectors
 * @param blocks output, ceil(num_points / 32) * 32 * padded_dim / 8 bytes
 */
void pack_codes(
    size_t padded_dim, const uint8_t* quantization_code, size_t num_points, uint8_t* blocks
);

/**
 * @brief Inverse of pack_codes: recover the compact quantization codes of the first
 * `num_points` vectors from their packed blocks. Padding lanes of a partial final batch
 * are ignored.
 *
 * @param padded_dim dimension of quantized data (i.e., quantization code)
 * @param blocks packed quantization code, as produced by pack_codes
 * @param num_points number of quantization codes to recover
 * @param quantization_code recovered codes, num_points * padded_dim / 8 bytes
 */
void unpack_codes(
    size_t padded_dim, const uint8_t* blocks, size_t num_points, uint8_t* quantization_code
);

}  // namespace rabitqlib::fastscan
