#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

#include "rabitqlib/core/detail/simd/pack_excode_dispatch.hpp"

namespace rabitqlib::quant::rabitq_impl::ex_bits {
// Requires dim % 16 == 0. Compiled in src/core/pack_excode.cpp.
void packing_1bit_excode(const uint8_t* o_raw, uint8_t* o_compact, size_t dim);

inline void packing_2bit_excode(const uint8_t* o_raw, uint8_t* o_compact, size_t dim) {
    ::rabitqlib::simd::packing_2bit_excode(o_raw, o_compact, dim);
}

inline void packing_3bit_excode(const uint8_t* o_raw, uint8_t* o_compact, size_t dim) {
    ::rabitqlib::simd::packing_3bit_excode(o_raw, o_compact, dim);
}

inline void packing_4bit_excode(const uint8_t* o_raw, uint8_t* o_compact, size_t dim) {
    ::rabitqlib::simd::packing_4bit_excode(o_raw, o_compact, dim);
}

inline void packing_5bit_excode(const uint8_t* o_raw, uint8_t* o_compact, size_t dim) {
    ::rabitqlib::simd::packing_5bit_excode(o_raw, o_compact, dim);
}

inline void packing_6bit_excode(const uint8_t* o_raw, uint8_t* o_compact, size_t dim) {
    ::rabitqlib::simd::packing_6bit_excode(o_raw, o_compact, dim);
}

inline void packing_7bit_excode(const uint8_t* o_raw, uint8_t* o_compact, size_t dim) {
    ::rabitqlib::simd::packing_7bit_excode(o_raw, o_compact, dim);
}

inline void packing_8bit_excode(const uint8_t* o_raw, uint8_t* o_compact, size_t dim) {
    std::memcpy(o_compact, o_raw, sizeof(uint8_t) * dim);
}

/**
 * @brief Pack one vector's extra-bit codes into dim * ex_bits / 8 bytes.
 * Layouts depend on bit width, not the selected SIMD backend. See
 * docs/docs/compact_code.md, "How to read the layouts" and "Final 32-coordinate
 * tail", for coordinate-to-bit mappings. The scalar mapping is implemented by
 * packed_bit and tail_code in src/simd/portable_generic.cpp.
 *
 * @param o_raw unpacked code, code for each dim is represented by uint8
 * @param o_compact compact format of code
 * @param dim dimension of code, a multiple of 32 for every supported bit width
 * @param ex_bits number of bits used for code, in [1, 8]; others throw
 *        std::invalid_argument. Compiled in src/core/pack_excode.cpp.
 */
void packing_rabitqplus_code(
    const uint8_t* o_raw, uint8_t* o_compact, size_t dim, size_t ex_bits
);

/**
 * @brief Inverse of packing_rabitqplus_code. Scalar for every width; the packed
 * layout does not depend on which backend wrote it.
 */
inline void unpacking_rabitqplus_code(
    const uint8_t* o_compact, uint8_t* o_raw, size_t dim, size_t ex_bits
) {
    ::rabitqlib::simd::unpacking_excode_generic(o_compact, o_raw, dim, ex_bits);
}
}  // namespace rabitqlib::quant::rabitq_impl::ex_bits
