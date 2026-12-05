#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

#include "rabitqlib/core/detail/unsupported_type.hpp"

// Compiled in src/utils/input_checks.cpp, so files compiled with other ISA flags all
// call the library's copy.

namespace rabitqlib {

// True when every float32 value is finite. The integer reduction lets portable
// builds check several values per instruction without relaxing floating-point
// compiler options, and never allocates.
bool all_finite(const float* values, size_t count);

// T is float or double.
template <typename T>
bool all_finite(const T*, size_t) {
    static_assert(
        rabitqlib::detail::kUnsupportedType<T>, "all_finite supports only float and double"
    );
    return false;
}

template <>
bool all_finite<float>(const float* values, size_t count);
template <>
bool all_finite<double>(const double* values, size_t count);

// Largest coordinate magnitude whose squared distances, their products in graph
// pruning, and rotated residuals stay inside float32; shared with clustering.
// dim == 0 has no such limit; FLT_MAX avoids dividing by zero and still leaves
// +/-Inf out of range.
float max_coordinate_magnitude(size_t dim);

// Reject vectors the indexes cannot quantize. `what` names the input in the message.
void check_coordinates(const float* values, size_t count, size_t dim, const char* what);

}  // namespace rabitqlib
