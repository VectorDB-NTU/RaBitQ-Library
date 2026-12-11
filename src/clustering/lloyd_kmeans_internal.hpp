#pragma once

// Member definitions of LloydKMeans. Included by the library sources that
// explicitly instantiate it for RaBitQKMeans and QGKMeans, and by tests that
// instantiate it with their own assignment policies.

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <numeric>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "kmeans_internal.hpp"
#include "rabitqlib/clustering/detail/kmeans.hpp"
#include "rabitqlib/core/detail/simd/matrix_dispatch.hpp"
#include "rabitqlib/index/types.hpp"
#include "rabitqlib/utils/openmp.hpp"
#include "rabitqlib/utils/space.hpp"
#include "rabitqlib/utils/tools.hpp"

namespace rabitqlib::clustering::detail {

template <typename Parameters, typename Assignment>
struct LloydKMeans<Parameters, Assignment>::LloydState {
    std::vector<float> centroids;
    std::vector<PID> assignments;
    std::vector<float> distances;
};

template <typename Parameters, typename Assignment>
struct LloydKMeans<Parameters, Assignment>::UpdatePartition {
    size_t first_cluster;
    size_t last_cluster;  // Exclusive; also bounds the accumulators we clear.
    std::vector<size_t> points;
};

template <typename Parameters, typename Assignment>
LloydKMeans<Parameters, Assignment>::LloydKMeans(size_t d, size_t k, const Parameters& cp)
    : Parameters(cp), d(d), k(k) {
    validate_parameters();
}

// Class-template members defaulted outside the class are emitted by the explicit
// instantiation definitions, also by MSVC; explicitly specialized members are not.
template <typename Parameters, typename Assignment>
LloydKMeans<Parameters, Assignment>::LloydKMeans(const LloydKMeans& other) = default;

template <typename Parameters, typename Assignment>
LloydKMeans<Parameters, Assignment>::LloydKMeans(LloydKMeans&& other) noexcept = default;

template <typename Parameters, typename Assignment>
LloydKMeans<Parameters, Assignment>& LloydKMeans<Parameters, Assignment>::operator=(
    const LloydKMeans& other
) {
    // Copy, then move: member-wise assignment could fail after replacing some
    // members, and the moves cannot throw.
    if (this != &other) {
        LloydKMeans copy(other);
        *this = std::move(copy);
    }
    return *this;
}

template <typename Parameters, typename Assignment>
LloydKMeans<Parameters, Assignment>& LloydKMeans<Parameters, Assignment>::operator=(
    LloydKMeans&& other
) noexcept = default;

template <typename Parameters, typename Assignment>
LloydKMeans<Parameters, Assignment>::~LloydKMeans() = default;

template <typename Parameters, typename Assignment>
void LloydKMeans<Parameters, Assignment>::train(size_t n, const float* x) {
    fit(n, x, true);
}

template <typename Parameters, typename Assignment>
void LloydKMeans<Parameters, Assignment>::train_centroids(size_t n, const float* x) {
    fit(n, x, false);
}

template <typename Parameters, typename Assignment>
void LloydKMeans<Parameters, Assignment>::fit(size_t n, const float* x, bool assign_all) {
    using Worker = typename Assignment::Worker;
    validate_parameters();
    if (x == nullptr) {
        throw std::invalid_argument(std::string(Assignment::kName) + " x must not be null");
    }
    if (n < k) {
        throw std::invalid_argument(std::string(Assignment::kName) + " requires n >= k");
    }
    const uint32_t num_workers = resolved_num_workers();
    validate_points(Assignment::kName, n, d, x, num_workers, "x");
    if (verbose && min_points_per_centroid > 0 && n / k < min_points_per_centroid) {
        std::cerr << "WARNING " << Assignment::kName << " clustering " << n << " points to "
                  << k << " centroids: please provide at least " << min_points_per_centroid
                  << " training points per centroid\n";
    }

    // Sample when n > k * max_points_per_centroid, without forming the product.
    const bool sampled =
        max_points_per_centroid != 0 && max_points_per_centroid <= (n - 1) / k;
    const size_t num_samples = sampled ? k * max_points_per_centroid : n;
    std::vector<float> samples;
    const float* training_points = x;
    if (sampled) {
        if (verbose) {
            std::cout << Assignment::kName << " sampling " << num_samples << " of " << n
                      << " training points\n";
        }
        const auto indices = sample_training_points(n, num_samples, seed);
        samples.resize(num_samples * d);
#pragma omp parallel for num_threads(num_workers) schedule(static)
        for (std::ptrdiff_t index = 0; index < static_cast<std::ptrdiff_t>(num_samples);
             ++index) {
            const auto sample = static_cast<size_t>(index);
            std::copy_n(x + indices[sample] * d, d, samples.data() + sample * d);
        }
        training_points = samples.data();
    }

    std::optional<Worker> assigner(
        std::in_place, d, k, training_points, num_samples, num_workers, *this
    );

    // Train into locals and commit only after the final assignment, so a
    // failure leaves the previous model intact. Retraining may therefore
    // borrow the previous centroids, or a subrange of them, as x.
    LloydState state;
    state.centroids.resize(k * d);
    state.assignments.resize(num_samples);
    state.distances.resize(num_samples);
    std::vector<KMeansIterationStats> stats;
    initialize_centroids(training_points, num_samples, state.centroids.data());
    if (spherical) {
        normalize_centroids(state.centroids.data());
    }

    std::vector<float> previous_centroids(state.centroids.size());
    std::vector<size_t> cluster_sizes(k);
    std::vector<double> sums(state.centroids.size());
    const size_t update_workers = std::min(k, static_cast<size_t>(num_workers));
    std::vector<UpdatePartition> update_partitions(update_workers);
    std::vector<size_t> update_worker_for_cluster(k);
    for (size_t worker = 0; worker < update_workers; ++worker) {
        auto& partition = update_partitions[worker];
        partition.first_cluster = k * worker / update_workers;
        partition.last_cluster = k * (worker + 1) / update_workers;
        for (size_t cluster = partition.first_cluster; cluster < partition.last_cluster;
             ++cluster) {
            update_worker_for_cluster[cluster] = worker;
        }
        partition.points.reserve(num_samples / update_workers);
    }
    double previous_obj = std::numeric_limits<double>::infinity();

    for (size_t iteration = 0; iteration < niter; ++iteration) {
        assigner->assign(
            state.centroids.data(), state.assignments.data(), state.distances.data()
        );
        // Assignment has finished borrowing the current centroids. Keep them
        // for the shift calculation and overwrite the other buffer with means.
        previous_centroids.swap(state.centroids);

        const double obj =
            std::accumulate(state.distances.begin(), state.distances.end(), 0.0);
        update_centroids(
            training_points,
            num_samples,
            state.assignments,
            sums,
            cluster_sizes,
            update_partitions,
            update_worker_for_cluster
        );
        const auto [nsplit, shift] = consolidate_centroids(
            training_points, num_samples, sums, cluster_sizes, previous_centroids, state
        );
        stats.push_back(KMeansIterationStats{iteration + 1, obj, shift, nsplit});

        if (verbose) {
            std::cout << Assignment::kName << " iteration " << iteration + 1 << "/" << niter
                      << " | objective=" << obj << " | shift=" << shift
                      << " | splits=" << nsplit << '\n';
        }

        const bool converged =
            detail::should_terminate_by_objective(previous_obj, obj, early_stop_threshold);
        previous_obj = obj;
        if (iteration > 0 && converged) {
            break;
        }
    }

    typename Assignment::ModelState model_state;
    assigner->store_model_state(model_state);
    double objective = 0.0;
    if (!assign_all) {
        std::vector<PID>().swap(state.assignments);
        std::vector<float>().swap(state.distances);
    } else {
        // Return assignments for the final centroids, not the centroids from
        // the beginning of the last update step.
        if (sampled) {
            // Release the sample and its encoded form before assigning all points.
            assigner.reset();
            std::vector<float>().swap(samples);
            state.assignments.resize(n);
            state.distances.resize(n);
            assign_points(
                n,
                x,
                num_workers,
                state.centroids.data(),
                model_state,
                state.assignments.data(),
                state.distances.data()
            );
        } else if (final_assignment == FinalAssignmentMode::Exact) {
            detail::exact_assign(
                x,
                state.centroids.data(),
                n,
                d,
                k,
                spherical,
                num_workers,
                state.assignments.data(),
                state.distances.data(),
                state.assignments.data()
            );
        } else {
            assigner->assign(
                state.centroids.data(),
                state.assignments.data(),
                state.distances.data(),
                true
            );
        }
        objective = std::accumulate(state.distances.begin(), state.distances.end(), 0.0);
    }

    // Commit: the previous results stay intact if anything above throws. Nothing
    // below throws: every policy's model state moves without throwing.
    assignment_state_ = std::move(model_state);
    centroids.swap(state.centroids);
    assignments.swap(state.assignments);
    distances.swap(state.distances);
    iteration_stats.swap(stats);
    final_obj = objective;
}

template <typename Parameters, typename Assignment>
void LloydKMeans<Parameters, Assignment>::assign(
    size_t n, const float* x, PID* point_assignments, float* point_distances
) const {
    using Worker = typename Assignment::Worker;
    validate_parameters();
    const uint32_t num_workers = resolved_num_workers();
    assign_trained(
        Assignment::kName,
        Worker::has_model_state(assignment_state_, d),
        d,
        k,
        centroids,
        n,
        x,
        point_assignments,
        point_distances,
        num_workers,
        [&] {
            assign_points(
                n,
                x,
                num_workers,
                centroids.data(),
                assignment_state_,
                point_assignments,
                point_distances
            );
        }
    );
}

template <typename Parameters, typename Assignment>
void LloydKMeans<Parameters, Assignment>::validate_parameters() const {
    using Worker = typename Assignment::Worker;
    validate_common_parameters(
        Assignment::kName, d, k, niter, "niter", num_threads, final_assignment
    );
    Worker::validate_parameters(k, *this);
    if (!std::isfinite(early_stop_threshold) || early_stop_threshold < 0.0 ||
        early_stop_threshold > 1.0) {
        throw std::invalid_argument(
            std::string(Assignment::kName) +
            " early_stop_threshold must be in the range [0, 1]"
        );
    }
}

template <typename Parameters, typename Assignment>
void LloydKMeans<Parameters, Assignment>::assign_points(
    size_t n,
    const float* x,
    uint32_t num_workers,
    const float* model_centroids,
    const typename Assignment::ModelState& model_state,
    PID* point_assignments,
    float* point_distances
) const {
    using Worker = typename Assignment::Worker;
    assign_with_mode(
        final_assignment,
        x,
        model_centroids,
        n,
        d,
        k,
        spherical,
        num_workers,
        point_assignments,
        point_distances,
        [&] {
            Worker::assign_with_state(
                d,
                k,
                model_centroids,
                x,
                n,
                num_workers,
                *this,
                model_state,
                point_assignments,
                point_distances
            );
        }
    );
}

template <typename Parameters, typename Assignment>
void LloydKMeans<Parameters, Assignment>::initialize_centroids(
    const float* x, size_t n, float* out
) const {
    std::vector<size_t> indices(n);
    std::iota(indices.begin(), indices.end(), size_t{0});
    std::mt19937 rng(seed);
    std::shuffle(indices.begin(), indices.end(), rng);
    for (size_t cluster = 0; cluster < k; ++cluster) {
        std::memcpy(out + cluster * d, x + indices[cluster] * d, d * sizeof(float));
    }
}

template <typename Parameters, typename Assignment>
void LloydKMeans<Parameters, Assignment>::update_centroids(
    const float* x,
    size_t n,
    const std::vector<PID>& training_assignments,
    std::vector<double>& sums,
    std::vector<size_t>& cluster_sizes,
    std::vector<UpdatePartition>& partitions,
    const std::vector<size_t>& worker_for_cluster
) const {
    for (auto& partition : partitions) {
        partition.points.clear();
    }
    // Keep point order within each cluster, preserving the original sums.
    for (size_t point = 0; point < n; ++point) {
        partitions[worker_for_cluster[training_assignments[point]]].points.push_back(point);
    }
    const uint32_t num_workers = resolved_num_workers();
    static_cast<void>(num_workers);
#pragma omp parallel for num_threads(num_workers) schedule(static)
    for (std::ptrdiff_t index = 0; index < static_cast<std::ptrdiff_t>(partitions.size());
         ++index) {
        const auto& partition = partitions[static_cast<size_t>(index)];
        // The same interval defines point ownership and accumulator clearing,
        // including empty clusters, independently of the physical thread team.
        const size_t first_cluster = partition.first_cluster;
        const size_t last_cluster = partition.last_cluster;
        std::fill_n(
            sums.data() + first_cluster * d, (last_cluster - first_cluster) * d, 0.0
        );
        std::fill_n(
            cluster_sizes.data() + first_cluster, last_cluster - first_cluster, size_t{0}
        );
        simd::accumulate_cluster_sums(
            x,
            partition.points.data(),
            partition.points.size(),
            d,
            training_assignments.data(),
            sums.data(),
            cluster_sizes.data()
        );
    }
}

template <typename Parameters, typename Assignment>
std::pair<size_t, double> LloydKMeans<Parameters, Assignment>::consolidate_centroids(
    const float* x,
    size_t n,
    const std::vector<double>& sums,
    std::vector<size_t>& cluster_sizes,
    const std::vector<float>& previous_centroids,
    LloydState& state
) const {
    const uint32_t num_workers = resolved_num_workers();
    // Means, normalization, and displacement share one worker team. Preserve
    // the per-centroid arithmetic; empty rows are measured after refilling.
    const auto cluster_shift = [&](size_t cluster) {
        return euclidean_sqr_f64(
            state.centroids.data() + cluster * d, previous_centroids.data() + cluster * d, d
        );
    };
    std::vector<double> cluster_shifts(k, 0.0);
#pragma omp parallel for num_threads(num_workers)
    for (std::ptrdiff_t index = 0; index < static_cast<std::ptrdiff_t>(k); ++index) {
        const size_t cluster = static_cast<size_t>(index);
        const double scale = cluster_sizes[cluster] == 0
                                 ? 0.0
                                 : 1.0 / static_cast<double>(cluster_sizes[cluster]);
        for (size_t dim = 0; dim < d; ++dim) {
            state.centroids[cluster * d + dim] =
                static_cast<float>(sums[cluster * d + dim] * scale);
        }
        if (spherical) {
            normalize_centroid(state.centroids.data() + cluster * d);
        }
        // Empty centroids contribute only after their replacement is known.
        if (cluster_sizes[cluster] != 0) {
            cluster_shifts[cluster] = cluster_shift(cluster);
        }
    }
    // Sum in cluster order: an OpenMP reduction combines the workers' sums in an
    // unspecified order, so its result could vary between runs.
    double shift = std::accumulate(cluster_shifts.begin(), cluster_shifts.end(), 0.0);

    const size_t nsplit = static_cast<size_t>(
        std::count(cluster_sizes.begin(), cluster_sizes.end(), size_t{0})
    );
    if (nsplit == 0) {
        return {0, shift};
    }

    const auto replace_empty_centroid = [&](size_t cluster, size_t point) {
        std::copy_n(x + point * d, d, state.centroids.data() + cluster * d);
        if (spherical) {
            normalize_centroid(state.centroids.data() + cluster * d);
        }
        --cluster_sizes[state.assignments[point]];
        cluster_sizes[cluster] = 1;
        shift += cluster_shift(cluster);
    };

    // Reuse the distance buffer after recording the pre-update objective.
    // Keep populated means intact and give unused centroids poorly fitted
    // training points. Unlike coordinate perturbations, this also works at zero.
    const auto distance_func = spherical ? dot_product_dis<float> : euclidean_sqr<float>;
    const auto less = [&](size_t left, size_t right) {
        return state.distances[left] == state.distances[right]
                   ? left > right
                   : state.distances[left] < state.distances[right];
    };
    if (nsplit == 1) {
        // A single empty centroid needs only one eligible maximum per worker.
        std::vector<size_t> best_points(num_workers, n);
#pragma omp parallel num_threads(num_workers)
        {
            size_t best = n;
#pragma omp for schedule(static)
            for (std::ptrdiff_t index = 0; index < static_cast<std::ptrdiff_t>(n);
                 ++index) {
                const size_t point = static_cast<size_t>(index);
                if (cluster_sizes[state.assignments[point]] <= 1) {
                    continue;
                }
                state.distances[point] = distance_func(
                    x + point * d, state.centroids.data() + state.assignments[point] * d, d
                );
                if (best == n || less(best, point)) {
                    best = point;
                }
            }
            best_points[static_cast<size_t>(omp_get_thread_num())] = best;
        }
        size_t point = n;
        for (const size_t candidate : best_points) {
            if (candidate != n && (point == n || less(point, candidate))) {
                point = candidate;
            }
        }
        assert(point != n);  // n >= k guarantees a donor with at least two points.
        const size_t cluster = static_cast<size_t>(
            std::find(cluster_sizes.begin(), cluster_sizes.end(), size_t{0}) -
            cluster_sizes.begin()
        );
        replace_empty_centroid(cluster, point);
        return {1, shift};
    }

#pragma omp parallel for num_threads(num_workers) schedule(static)
    for (std::ptrdiff_t index = 0; index < static_cast<std::ptrdiff_t>(n); ++index) {
        const size_t point = static_cast<size_t>(index);
        state.distances[point] = distance_func(
            x + point * d, state.centroids.data() + state.assignments[point] * d, d
        );
    }
    std::vector<size_t> candidates(n);
    std::iota(candidates.begin(), candidates.end(), size_t{0});
    std::make_heap(candidates.begin(), candidates.end(), less);
    for (size_t cluster = 0; cluster < k; ++cluster) {
        if (cluster_sizes[cluster] != 0) {
            continue;
        }
        size_t point = 0;
        do {
            point = candidates.front();
            std::pop_heap(candidates.begin(), candidates.end(), less);
            candidates.pop_back();
        } while (cluster_sizes[state.assignments[point]] <= 1);
        replace_empty_centroid(cluster, point);
    }
    return {nsplit, shift};
}

template <typename Parameters, typename Assignment>
void LloydKMeans<Parameters, Assignment>::normalize_centroid(float* centroid) const {
    const double norm_sqr = l2norm_sqr_f64(centroid, d);
    if (norm_sqr == 0) {
        return;
    }
    const double scale = 1.0 / std::sqrt(norm_sqr);
    for (size_t dim = 0; dim < d; ++dim) {
        centroid[dim] = static_cast<float>(centroid[dim] * scale);
    }
}

template <typename Parameters, typename Assignment>
void LloydKMeans<Parameters, Assignment>::normalize_centroids(
    float* model_centroids
) const {
    const uint32_t num_workers = resolved_num_workers();
    static_cast<void>(num_workers);
#pragma omp parallel for num_threads(num_workers)
    for (std::ptrdiff_t index = 0; index < static_cast<std::ptrdiff_t>(k); ++index) {
        const size_t cluster = static_cast<size_t>(index);
        normalize_centroid(model_centroids + cluster * d);
    }
}

template <typename Parameters, typename Assignment>
uint32_t LloydKMeans<Parameters, Assignment>::resolved_num_workers() const {
    return static_cast<uint32_t>(resolve_num_threads(num_threads));
}

}  // namespace rabitqlib::clustering::detail
