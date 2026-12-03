#pragma once

#include <cstddef>

namespace rabitqlib::simd::detail {

// Returns padded_dim floats of thread-local storage for the FHT/block gathers. Defined in
// portable_generic.cpp so that thread-local initialization stays in generic code.
float* fht_block_scratch(size_t padded_dim);

}  // namespace rabitqlib::simd::detail
