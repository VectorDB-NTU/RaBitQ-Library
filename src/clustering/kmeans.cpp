#include "rabitqlib/clustering/detail/kmeans.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "kmeans_internal.hpp"
#include "rabitqlib/core/detail/simd/matrix_dispatch.hpp"
#include "rabitqlib/core/rotator.hpp"
#include "rabitqlib/index/detail/parallel_exception.hpp"
#include "rabitqlib/index/types.hpp"
#include "rabitqlib/utils/cpu_features.hpp"
#include "rabitqlib/utils/input_checks.hpp"
#include "rabitqlib/utils/openmp.hpp"

namespace rabitqlib::clustering::detail {

bool should_terminate_by_objective(
    double previous_objective, double objective, double early_stop_threshold
) {
    if (previous_objective == 0.0) {
        return objective == 0.0;
    }
    const double change =
        std::abs(previous_objective - objective) / std::abs(previous_objective);
    return change <= early_stop_threshold;
}

double l2norm_sqr_f64(const float* vector, size_t d) {
    double result = 0.0;
    for (size_t dim = 0; dim < d; ++dim) {
        const double value = vector[dim];
        result += value * value;
    }
    return result;
}

double euclidean_sqr_f64(const float* a, const float* b, size_t d) {
    double result = 0.0;
    for (size_t dim = 0; dim < d; ++dim) {
        const double difference = static_cast<double>(a[dim]) - b[dim];
        result += difference * difference;
    }
    return result;
}

void exact_assign(
    const float* x,
    const float* centroids,
    size_t n,
    size_t d,
    size_t k,
    bool spherical,
    uint32_t num_workers,
    PID* assignments,
    float* distances,
    const PID* previous_assignments,
    const double* centroid_norms
) {
    constexpr size_t kMaxPointBlock = 128;
    // Larger row blocks amortize packing on the AVX-512 Eigen backend. Retain
    // smaller blocks on other backends and require at least two blocks per
    // worker to avoid doubling the work of a worker handling a small tail.
    const size_t point_block =
        cpu::has_avx512_core() && k >= 256 && n / num_workers >= 2 * kMaxPointBlock
            ? kMaxPointBlock
            : 64;
    constexpr size_t kCentroidBlock = 256;
    const size_t blocks = 1 + (n - 1) / point_block;
    const auto team_size = static_cast<uint32_t>(std::min<size_t>(num_workers, blocks));
    std::vector<double> computed_norms(centroid_norms == nullptr ? k : 0);
    const double* norms =
        centroid_norms != nullptr ? centroid_norms : computed_norms.data();
    std::vector<std::vector<float>> products(
        team_size, std::vector<float>(point_block * std::min(k, kCentroidBlock))
    );
    index_detail::ParallelException failure;

    const auto exact_distance = [d, spherical](const float* vector, const float* centroid) {
        double distance = 0.0;
        if (spherical) {
            for (size_t dim = 0; dim < d; ++dim) {
                distance -= static_cast<double>(vector[dim]) * centroid[dim];
            }
            distance += 1.0;
        } else {
            distance = euclidean_sqr_f64(vector, centroid, d);
        }
        return distance;
    };

    // For d <= 65536, this exceeds the float dot-product error bound
    // gamma_d * sum(abs(x_i*c_i)), using 2*abs(x_i*c_i) <= x_i^2+c_i^2.
    // The slack also covers double norm/distance rounding and underflow.
    const double error_scale = 8.0 * static_cast<double>(d) *
                               static_cast<double>(std::numeric_limits<float>::epsilon());
    const double error_floor =
        8.0 * static_cast<double>(d) * std::numeric_limits<float>::min() +
        8.0 * std::numeric_limits<double>::epsilon();
#pragma omp parallel num_threads(team_size)
    {
        // Set only this OpenMP task's ICV, not Eigen's process-global thread limit.
        // This also prevents nested GEMM teams when the outer team has one worker.
        omp_set_num_threads(1);
        const auto thread = static_cast<size_t>(omp_get_thread_num());
        float* dots = products[thread].data();
        std::array<double, kMaxPointBlock> point_norms{};
        std::array<double, kMaxPointBlock> best_distances{};
        // Reuse this worker team for norms and assignment. The implicit barrier
        // publishes all centroid norms before any matrix tile is screened. Every
        // thread takes the same branch.
        if (centroid_norms == nullptr) {
#pragma omp for schedule(static)
            for (std::ptrdiff_t cluster = 0; cluster < static_cast<std::ptrdiff_t>(k);
                 ++cluster) {
                computed_norms[static_cast<size_t>(cluster)] =
                    l2norm_sqr_f64(centroids + static_cast<size_t>(cluster) * d, d);
            }
        }
#pragma omp for schedule(static)
        for (std::ptrdiff_t block = 0; block < static_cast<std::ptrdiff_t>(blocks);
             ++block) {
            if (failure.failed()) {
                continue;
            }
            try {
                const size_t first_point = static_cast<size_t>(block) * point_block;
                const size_t rows = std::min(point_block, n - first_point);
                for (size_t row = 0; row < rows; ++row) {
                    const float* vector = x + (first_point + row) * d;
                    point_norms[row] = l2norm_sqr_f64(vector, d);
                    best_distances[row] = std::numeric_limits<double>::infinity();
                    if (previous_assignments != nullptr) {
                        const size_t point = first_point + row;
                        const PID previous = previous_assignments[point];
                        assert(previous < k);
                        best_distances[row] =
                            exact_distance(vector, centroids + previous * d);
                        assignments[point] = previous;
                    }
                }
                for (size_t first_cluster = 0; first_cluster < k;
                     first_cluster += kCentroidBlock) {
                    const size_t cols = std::min(kCentroidBlock, k - first_cluster);
                    simd::matrix_product_transposed(
                        x + first_point * d,
                        centroids + first_cluster * d,
                        dots,
                        rows,
                        d,
                        cols
                    );
                    for (size_t row = 0; row < rows; ++row) {
                        const size_t point = first_point + row;
                        const float* vector = x + point * d;
                        for (size_t col = 0; col < cols; ++col) {
                            const size_t cluster = first_cluster + col;
                            const double norm_sum = point_norms[row] + norms[cluster];
                            const double dot = dots[row * cols + col];
                            const double estimate =
                                spherical ? 1.0 - dot : norm_sum - 2.0 * dot;
                            const double error = error_scale * norm_sum + error_floor;
                            if (estimate > best_distances[row] + error) {
                                continue;
                            }
                            const float* centroid = centroids + cluster * d;
                            const double distance = exact_distance(vector, centroid);
                            // The hint may have a higher ID than an equally good
                            // centroid. Preserve the original lowest-ID tie rule.
                            if (distance < best_distances[row] ||
                                (distance == best_distances[row] &&
                                 cluster < assignments[point])) {
                                assignments[point] = static_cast<PID>(cluster);
                                best_distances[row] = distance;
                            }
                        }
                    }
                }
                for (size_t row = 0; row < rows; ++row) {
                    distances[first_point + row] = static_cast<float>(best_distances[row]);
                }
            } catch (...) { failure.capture(); }
        }
    }
    failure.rethrow();
}

std::vector<size_t> sample_training_points(size_t n, size_t count, uint32_t seed) {
    assert(count <= n);
    std::vector<size_t> indices(n);
    std::iota(indices.begin(), indices.end(), size_t{0});
    std::seed_seq sequence{seed, uint32_t{1}};
    std::mt19937 rng(sequence);
    for (size_t i = 0; i < count; ++i) {
        std::uniform_int_distribution<size_t> pick(i, n - 1);
        std::swap(indices[i], indices[pick(rng)]);
    }
    indices.resize(count);
    std::sort(indices.begin(), indices.end());
    return indices;
}

void validate_points(
    const char* component,
    size_t n,
    size_t d,
    const float* x,
    uint32_t num_workers,
    const char* name
) {
    if (n > static_cast<size_t>(std::numeric_limits<std::ptrdiff_t>::max()) / d) {
        throw std::invalid_argument(
            std::string(component) + " input dimensions overflow ptrdiff_t"
        );
    }
    // The index bound, so training accepts every point the indexes accept.
    const float max_coordinate = max_coordinate_magnitude(d);
    bool in_range = true;
    bool finite = true;
    static_cast<void>(num_workers);
#pragma omp parallel for num_threads(num_workers) reduction(&& : finite, in_range) \
    schedule(static)
    for (std::ptrdiff_t index = 0; index < static_cast<std::ptrdiff_t>(n * d); ++index) {
        const size_t i = static_cast<size_t>(index);
        finite = finite && std::isfinite(x[i]);
        in_range = in_range && std::abs(x[i]) <= max_coordinate;
    }
    if (!finite) {
        throw std::invalid_argument(
            std::string(component) + " " + name + " must contain only finite values"
        );
    }
    if (!in_range) {
        throw std::invalid_argument(
            std::string(component) + " " + name +
            " exceeds the safe float32 coordinate range"
        );
    }
}

void validate_common_parameters(
    const char* component,
    size_t d,
    size_t k,
    size_t iterations,
    const char* iterations_name,
    uint32_t num_threads,
    FinalAssignmentMode final_assignment
) {
    if (d == 0 || k == 0 || iterations == 0) {
        throw std::invalid_argument(
            std::string(component) + " d, k, and " + iterations_name + " must be positive"
        );
    }
    if (!supported_dim(RotatorType::FhtBlockRotator, d)) {
        throw std::invalid_argument(
            std::string(component) +
            " currently requires dimensions in the range [64, 65536]"
        );
    }
    if (num_threads > static_cast<uint32_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument(
            std::string(component) + " num_threads must fit in an OpenMP int"
        );
    }
    if (final_assignment != FinalAssignmentMode::Approximate &&
        final_assignment != FinalAssignmentMode::Exact) {
        throw std::invalid_argument(
            std::string(component) + " final_assignment mode is invalid"
        );
    }
}

}  // namespace rabitqlib::clustering::detail
