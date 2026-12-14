#include "rabitqlib/core/detail/random_matrix.hpp"

#include <cstddef>
#include <optional>
#include <random>

#include "rabitqlib/core/detail/eigen.hpp"
#include "random_matrix_internal.hpp"

namespace rabitqlib::detail {
namespace {

// Before 0.10 this body was inline in utils/space.hpp; the sequence is unchanged.
template <typename T>
void fill_random_gaussian_impl(
    T* out, size_t rows, size_t cols, std::optional<unsigned> seed
) {
    std::mt19937 gen(seed.has_value() ? *seed : std::random_device{}());
    std::normal_distribution<T> dist(0, 1);

    for (size_t i = 0; i < rows; ++i) {
        for (size_t j = 0; j < cols; ++j) {
            out[(i * cols) + j] = dist(gen);
        }
    }
}

template <typename T>
RowMajorMatrix<T> random_gaussian_matrix_impl(
    size_t rows, size_t cols, std::optional<unsigned> seed
) {
    RowMajorMatrix<T> rand(rows, cols);
    fill_random_gaussian_impl(rand.data(), rows, cols, seed);
    return rand;
}

}  // namespace

void fill_random_gaussian(
    float* out, size_t rows, size_t cols, std::optional<unsigned> seed
) {
    fill_random_gaussian_impl(out, rows, cols, seed);
}

void fill_random_gaussian(
    double* out, size_t rows, size_t cols, std::optional<unsigned> seed
) {
    fill_random_gaussian_impl(out, rows, cols, seed);
}

template <>
RowMajorMatrix<float> random_gaussian_matrix<float>(
    size_t rows, size_t cols, std::optional<unsigned> seed
) {
    return random_gaussian_matrix_impl<float>(rows, cols, seed);
}

template <>
RowMajorMatrix<double> random_gaussian_matrix<double>(
    size_t rows, size_t cols, std::optional<unsigned> seed
) {
    return random_gaussian_matrix_impl<double>(rows, cols, seed);
}

}  // namespace rabitqlib::detail
