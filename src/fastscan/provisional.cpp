#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "rabitqlib/core/api.hpp"
#include "rabitqlib/fastscan/data_layout.hpp"
#include "rabitqlib/fastscan/pack_codes.hpp"
#include "rabitqlib/fastscan/provisional/quantize.hpp"

namespace rabitqlib::quant::provisional {
namespace {
// Bit-reversal of every byte value.
constexpr std::array<uint8_t, 256> kReversedBytes = [] {
    std::array<uint8_t, 256> table{};
    for (size_t value = 0; value < table.size(); ++value) {
        uint8_t reversed = 0;
        for (size_t bit = 0; bit < 8; ++bit) {
            reversed =
                static_cast<uint8_t>(reversed | (((value >> bit) & 1U) << (7 - bit)));
        }
        table[value] = reversed;
    }
    return table;
}();
}  // namespace

void pack_fastscan_blocks(
    const uint8_t* bitsets,
    const v1::Factors* factors,
    size_t num_points,
    size_t dim,
    uint8_t* blocks
) {
    if (dim == 0 || dim % 32 != 0) {
        throw std::invalid_argument("dim must be a positive multiple of 32");
    }
    const size_t cols = dim / 8;
    const size_t block_bytes = BatchDataMap<float>::data_bytes(dim);
    // One block of sign bytes in the order the FastScan packer reads: the first
    // coordinate of each byte in its highest bit.
    std::vector<uint8_t> msb_first(fastscan::kBatchSize * cols);
    for (size_t begin = 0; begin < num_points; begin += fastscan::kBatchSize) {
        const size_t lanes = std::min(fastscan::kBatchSize, num_points - begin);
        const uint8_t* rows = bitsets + (begin * cols);
        for (size_t byte = 0; byte < lanes * cols; ++byte) {
            msb_first[byte] = kReversedBytes[rows[byte]];
        }
        uint8_t* block = blocks + ((begin / fastscan::kBatchSize) * block_bytes);
        fastscan::pack_codes(dim, msb_first.data(), lanes, block);
        BatchDataMap<float> map(reinterpret_cast<char*>(block), dim);
        for (size_t lane = 0; lane < fastscan::kBatchSize; ++lane) {
            const v1::Factors f = lane < lanes ? factors[begin + lane] : v1::Factors{};
            map.f_add()[lane] = f.add;
            map.f_rescale()[lane] = f.rescale;
            map.f_error()[lane] = f.error;
        }
    }
}

}  // namespace rabitqlib::quant::provisional
