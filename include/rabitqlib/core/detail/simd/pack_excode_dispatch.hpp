#pragma once

#include <cstddef>
#include <cstdint>

namespace rabitqlib::simd {

void packing_2bit_excode(const uint8_t* o_raw, uint8_t* o_compact, size_t dim);
void packing_3bit_excode(const uint8_t* o_raw, uint8_t* o_compact, size_t dim);
void packing_4bit_excode(const uint8_t* o_raw, uint8_t* o_compact, size_t dim);
void packing_5bit_excode(const uint8_t* o_raw, uint8_t* o_compact, size_t dim);
void packing_6bit_excode(const uint8_t* o_raw, uint8_t* o_compact, size_t dim);
void packing_7bit_excode(const uint8_t* o_raw, uint8_t* o_compact, size_t dim);

// Inverse of the packers above, for bits in [1, 8]. It has no dispatcher:
// unpacking_rabitqplus_code calls it directly.
void unpacking_excode_generic(
    const uint8_t* o_compact, uint8_t* o_raw, size_t dim, size_t bits
);

}  // namespace rabitqlib::simd
