#pragma once

#include <cstddef>
#include <optional>

namespace rabitqlib::detail {

// Write rows x cols standard normal values, row-major, to out: the sequence
// random_gaussian_matrix returns for the same seed (no seed: a random one). For callers
// that keep Eigen out of their translation unit or rename it.
void fill_random_gaussian(
    float* out, size_t rows, size_t cols, std::optional<unsigned> seed
);
void fill_random_gaussian(
    double* out, size_t rows, size_t cols, std::optional<unsigned> seed
);

}  // namespace rabitqlib::detail
