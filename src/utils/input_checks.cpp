#include "rabitqlib/utils/input_checks.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

namespace rabitqlib {

bool all_finite(const float* values, size_t count) {
    static_assert(
        sizeof(float) == sizeof(uint32_t) && std::numeric_limits<float>::is_iec559
    );
    uint32_t nonfinite = 0;
    for (size_t i = 0; i < count; ++i) {
        uint32_t bits;
        std::memcpy(&bits, values + i, sizeof(bits));
        nonfinite |= static_cast<uint32_t>((bits & 0x7f800000U) == 0x7f800000U);
    }
    return nonfinite == 0;
}

template <>
bool all_finite<float>(const float* values, size_t count) {
    return all_finite(values, count);
}

template <>
bool all_finite<double>(const double* values, size_t count) {
    size_t nonfinite = 0;
    for (size_t i = 0; i < count; ++i) {
        nonfinite += static_cast<size_t>(!std::isfinite(values[i]));
    }
    return nonfinite == 0;
}

float max_coordinate_magnitude(size_t dim) {
    if (dim == 0) {
        return std::numeric_limits<float>::max();
    }
    return static_cast<float>(std::sqrt(
        std::sqrt(static_cast<double>(std::numeric_limits<float>::max())) /
        (64.0 * static_cast<double>(dim))
    ));
}

void check_coordinates(const float* values, size_t count, size_t dim, const char* what) {
    const float bound = max_coordinate_magnitude(dim);
    size_t out_of_range = 0;
    for (size_t i = 0; i < count; ++i) {
        out_of_range += static_cast<size_t>(!(std::fabs(values[i]) <= bound));
    }
    if (out_of_range != 0) {
        if (!all_finite(values, count)) {
            throw std::invalid_argument(
                std::string(what) + " must contain only finite values"
            );
        }
        throw std::invalid_argument(
            std::string(what) + " exceeds the safe float32 coordinate range"
        );
    }
}

}  // namespace rabitqlib
