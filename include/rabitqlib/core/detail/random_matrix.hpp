#pragma once

#include <cstddef>
#include <optional>

#include "rabitqlib/core/detail/eigen.hpp"
#include "rabitqlib/core/detail/unsupported_type.hpp"

namespace rabitqlib::detail {

// rows x cols standard normal entries from std::mt19937 and std::normal_distribution,
// seeded by `seed` or std::random_device. Compiled in src/core/random_matrix.cpp rather
// than in each caller; the standard-library templates it calls are inline, so a caller
// that instantiates them with other flags can still supply their code. T is float or
// double.
template <typename T>
RowMajorMatrix<T> random_gaussian_matrix(
    size_t, size_t, std::optional<unsigned> = std::nullopt
) {
    static_assert(
        rabitqlib::detail::kUnsupportedType<T>,
        "random_gaussian_matrix supports only float and double"
    );
    return {};
}

template <>
RowMajorMatrix<float> random_gaussian_matrix<float>(
    size_t rows, size_t cols, std::optional<unsigned> seed
);
template <>
RowMajorMatrix<double> random_gaussian_matrix<double>(
    size_t rows, size_t cols, std::optional<unsigned> seed
);

}  // namespace rabitqlib::detail
