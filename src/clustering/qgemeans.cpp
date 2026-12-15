// QGEMeans: the e-means algorithm of emeans.hpp with SymphonyQG assignment. This
// file compiles with -ffp-contract=off (see CMakeLists.txt), so every function here
// that rounds float arithmetic is defined once, out of line, in this file.

#include "rabitqlib/clustering/qgemeans.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "emeans_internal.hpp"
#include "kmeans_internal.hpp"
#include "qg_assigner_internal.hpp"
#include "qgemeans_internal.hpp"
#include "rabitqlib/clustering/detail/centroid_graph_cache.hpp"
#include "rabitqlib/clustering/detail/emeans.hpp"
#include "rabitqlib/core/metric.hpp"
#include "rabitqlib/index/types.hpp"
#include "rabitqlib/utils/input_checks.hpp"
#include "rabitqlib/utils/openmp.hpp"  // IWYU pragma: keep (configuration macros)
#include "rabitqlib/utils/tools.hpp"

namespace rabitqlib::qgemeans {

namespace detail {

// Nearest power of two to value, 1 below 1.
size_t round_power_of_two(double value) {
    if (value <= 1) {
        return 1;
    }
    const size_t low = size_t{1} << static_cast<int>(std::floor(std::log2(value)));
    const auto high = static_cast<double>(2 * low);
    return value / static_cast<double>(low) < high / value ? low : 2 * low;
}

// Requires n >= 1 and niter >= 1.
Recipe resolve_recipe(size_t n, size_t k, size_t niter, size_t batch_size) {
    const auto nd = static_cast<double>(n);
    const auto kd = static_cast<double>(k);
    const auto td = static_cast<double>(niter);
    if (batch_size == 0) {
        const double law =
            kBatchC * std::pow(kd, kBatchK) * std::pow(nd, kBatchN) * std::pow(td, kBatchT);
        // Rounding is monotone, so capping first gives the same power of two and
        // keeps an extreme law within the shift range of round_power_of_two.
        batch_size = round_power_of_two(std::min(law, nd / 2));
    }
    batch_size = std::max<size_t>(1, std::min(batch_size, n));
    double alpha0 = kAlphaC * std::pow(kd, kAlphaK) *
                    std::pow(static_cast<double>(batch_size), kAlphaB) *
                    std::pow(nd, kAlphaN) * std::pow(td, kAlphaT);
    alpha0 = std::min(std::max(alpha0, 1e-4), 1.0);
    const size_t steps = (n + batch_size - 1) / batch_size;
    return {batch_size, alpha0, steps, steps * niter};
}

double scheduled_alpha(double alpha0, size_t step, size_t total_steps) {
    const double fraction = static_cast<double>(std::min(step, total_steps)) /
                            static_cast<double>(std::max<size_t>(1, total_steps));
    const double cosine = 0.5 * (1.0 + std::cos(kPi * fraction));
    return alpha0 * (kAlphaMinFactor + ((1.0 - kAlphaMinFactor) * cosine));
}

size_t rebuild_gap(size_t step, size_t total_steps, size_t max_gap) {
    if (max_gap <= 1) {
        return 1;
    }
    const double progress =
        static_cast<double>(step) / static_cast<double>(std::max<size_t>(1, total_steps));
    if (progress < kRebuildWarmup) {
        return 1;
    }
    const double grown = (progress - kRebuildWarmup) / (1.0 - kRebuildWarmup);
    return 1 + static_cast<size_t>((grown * static_cast<double>(max_gap - 1)) + 0.5);
}

GraphSchedule::GraphSchedule(size_t total_steps, size_t max_gap)
    : total_steps_(total_steps), max_gap_(max_gap) {}

bool GraphSchedule::rebuild_due(size_t step) const {
    return step == 0 || step - last_rebuild_ >= rebuild_gap(step, total_steps_, max_gap_);
}

void GraphSchedule::rebuilt(size_t step) { last_rebuild_ = step; }

bool GraphSchedule::revive_after(size_t step) {
    if ((step + 1) % kReviveEvery == 0) {
        revival_pending_ = true;
    }
    if (revival_pending_ && (step + 1 == total_steps_ || rebuild_due(step + 1))) {
        revival_pending_ = false;
        return true;
    }
    return false;
}

// A pass seed equal to the initialization seed moves by the golden-ratio
// constant, so a pass never replays the initialization draw.
uint32_t iteration_seed(uint64_t seed, uint64_t iteration) {
    auto value = static_cast<uint32_t>((seed * 1000003ULL + iteration) % (1ULL << 32));
    if (value == static_cast<uint32_t>(seed)) {
        value += 0x9E3779B9U;
    }
    return value;
}

// Uniform double in (0, 1) from 53 random bits, so the axis draws do not depend on
// the standard library. The initial rows and pass orders use std distributions,
// so results are reproducible for one toolchain only.
double open_uniform(std::mt19937_64& rng) {
    constexpr double kScale = 1.0 / 9007199254740992.0;  // 2^-53
    return (static_cast<double>(rng() >> 11) + 0.5) * kScale;
}

// Initial centroids are k distinct random rows; every centroid starts with the
// reference's small initial mass.
void initialize(
    EMeansState& state,
    size_t d,
    size_t k,
    size_t n,
    const float* x,
    size_t batch,
    uint32_t seed
) {
    state.d = d;
    state.k = k;
    state.centroids.resize(k * d);
    {
        std::mt19937_64 rng(seed);
        std::vector<size_t> rows(n);
        std::iota(rows.begin(), rows.end(), size_t{0});
        for (size_t cluster = 0; cluster < k; ++cluster) {
            std::uniform_int_distribution<size_t> pick(cluster, n - 1);
            std::swap(rows[cluster], rows[pick(rng)]);
            std::copy_n(x + rows[cluster] * d, d, state.centroids.data() + cluster * d);
        }
    }
    state.mass.assign(k, kInitialMass);
    state.split_rng.seed(seed);
    state.pass_counts.assign(k, 0.0);
    state.removal.assign(k * (d + 1), 0.0F);
    state.axis_scale = 1.0;
    // Random unit initial axes: k rows of d standard normals (Box-Muller), each
    // normalized in double. Same distribution as the reference, not the same values.
    state.axes.resize(k * d);
    std::vector<double> axis(d);
    for (size_t cluster = 0; cluster < k; ++cluster) {
        double norm2 = 0.0;
        for (size_t dim = 0; dim < d; ++dim) {
            const double radius = std::sqrt(-2.0 * std::log(open_uniform(state.split_rng)));
            const double angle = 2.0 * kPi * open_uniform(state.split_rng);
            axis[dim] = radius * std::cos(angle);
            norm2 += axis[dim] * axis[dim];
        }
        const double norm = std::sqrt(norm2);
        for (size_t dim = 0; dim < d; ++dim) {
            state.axes[cluster * d + dim] = static_cast<float>(axis[dim] / norm);
        }
    }
    state.batch_sums.resize(k * d);
    state.batch_counts.resize(k);
    state.batch_removal.assign(k * (d + 1), 0.0F);
    state.batch_assignments.resize(batch);
    state.batch_distances.resize(batch);
    state.batch_second_distances.resize(batch);
    state.offsets.resize(k + 1);
    state.members.resize(batch);
    state.cluster_objectives.resize(k);
    state.cursor.resize(k);
    state.costs.resize(k);
    state.axis_norms.resize(k);
    state.candidates.reserve(k);
    state.donors.reserve(k);
    state.sorted_costs.resize(k);
}

// Starts a pass: resets the pass counts, and in the last pass the pass sums that
// close the means.
void start_iteration(EMeansState& state, bool last) {
    std::fill(state.pass_counts.begin(), state.pass_counts.end(), 0.0);
    if (last) {
        state.pass_sums.assign(state.k * state.d, 0.0F);
    }
}

// Per-centroid sums and counts of one batch, in float32 as the reference, over
// members in batch order, and the removal statistics of cost-based revival: for
// a vector with residual y to its centroid and p = <y, axis>, p * y is added to
// U and d2 - d1 to R (zero when not finite). Returns the batch's assignment
// objective.
double accumulate(
    EMeansState& state,
    const float* x,
    const size_t* rows,
    size_t count,
    uint32_t num_workers
) {
    const size_t d = state.d;
    const size_t k = state.k;
    auto& offsets = state.offsets;
    std::fill(offsets.begin(), offsets.end(), size_t{0});
    for (size_t i = 0; i < count; ++i) {
        ++offsets[state.batch_assignments[i] + 1];
    }
    std::partial_sum(offsets.begin(), offsets.end(), offsets.begin());
    auto& cursor = state.cursor;
    std::copy(offsets.begin(), offsets.end() - 1, cursor.begin());
    for (size_t i = 0; i < count; ++i) {
        state.members[cursor[state.batch_assignments[i]]++] = i;
    }
    static_cast<void>(num_workers);
    // The loop must not allocate: an exception thrown inside an OpenMP region
    // terminates the process instead of reaching the caller. The second loop
    // therefore recomputes each residual rather than storing it in a buffer; the
    // file is compiled without floating-point contraction, so the values match.
#pragma omp parallel for num_threads(num_workers) schedule(dynamic, 16)
    for (std::ptrdiff_t index = 0; index < static_cast<std::ptrdiff_t>(k); ++index) {
        const auto cluster = static_cast<size_t>(index);
        float* sums = state.batch_sums.data() + cluster * d;
        float* removal = state.batch_removal.data() + cluster * (d + 1);
        const float* centroid = state.centroids.data() + cluster * d;
        const float* axis = state.axes.data() + cluster * d;
        std::fill_n(sums, d, 0.0F);
        std::fill_n(removal, d + 1, 0.0F);
        double cluster_objective = 0.0;
        for (size_t m = offsets[cluster]; m < offsets[cluster + 1]; ++m) {
            const size_t i = state.members[m];
            const float* row = x + rows[i] * d;
            float projection = 0.0F;
            for (size_t dim = 0; dim < d; ++dim) {
                sums[dim] += row[dim];
                projection += (row[dim] - centroid[dim]) * axis[dim];
            }
            for (size_t dim = 0; dim < d; ++dim) {
                removal[dim] += projection * (row[dim] - centroid[dim]);
            }
            const float margin = state.batch_second_distances[i] - state.batch_distances[i];
            removal[d] += std::isfinite(margin) ? margin : 0.0F;
            cluster_objective += state.batch_distances[i];
        }
        state.cluster_objectives[cluster] = cluster_objective;
        state.batch_counts[cluster] =
            static_cast<float>(offsets[cluster + 1] - offsets[cluster]);
    }
    // Summed in cluster order, so the objective does not depend on scheduling.
    return std::accumulate(
        state.cluster_objectives.begin(), state.cluster_objectives.end(), 0.0
    );
}

// Algorithm 1, line 8: mass' = (1 - alpha) mass + alpha count, and each
// centroid moves toward its batch mean by alpha count / mass'. The removal
// statistics take the same step: R' = (1 - alpha) R + alpha R_batch, and U
// decays through the shared axis_scale while each assigned centroid adds its
// batch term and renews its unit axis U / |U| (Oja's rule).
void apply_statistics(
    EMeansState& state, double alpha_value, bool last, uint32_t num_workers
) {
    const size_t d = state.d;
    const size_t k = state.k;
    const auto alpha = static_cast<float>(alpha_value);
    const auto decay = static_cast<float>(1.0 - alpha_value);
    const bool replace_mass = alpha_value == 1.0;
    double scale = state.axis_scale * (1.0 - alpha_value);
    if (!(scale > 0x1p-32)) {
        const auto factor = static_cast<float>(scale);
        for (size_t cluster = 0; cluster < k; ++cluster) {
            float* u = state.removal.data() + cluster * (d + 1);
            for (size_t dim = 0; dim < d; ++dim) {
                u[dim] *= factor;
            }
        }
        scale = 1.0;
    }
    state.axis_scale = scale;
    const auto axis_weight = static_cast<float>(alpha_value / scale);
    const float bound = max_coordinate_magnitude(d);
    static_cast<void>(num_workers);
#pragma omp parallel for num_threads(num_workers) schedule(static)
    for (std::ptrdiff_t index = 0; index < static_cast<std::ptrdiff_t>(k); ++index) {
        const auto cluster = static_cast<size_t>(index);
        const float count = state.batch_counts[cluster];
        state.pass_counts[cluster] += count;
        const float* sums = state.batch_sums.data() + cluster * d;
        if (last) {
            float* pass = state.pass_sums.data() + cluster * d;
            for (size_t dim = 0; dim < d; ++dim) {
                pass[dim] += sums[dim];
            }
        }
        if (!replace_mass) {
            state.mass[cluster] *= decay;
        }
        float* removal = state.removal.data() + cluster * (d + 1);
        const float* batch_removal = state.batch_removal.data() + cluster * (d + 1);
        removal[d] = (decay * removal[d]) + (alpha * batch_removal[d]);
        if (count <= 0) {
            continue;
        }
        double norm2 = 0.0;
        for (size_t dim = 0; dim < d; ++dim) {
            removal[dim] += axis_weight * batch_removal[dim];
            norm2 += static_cast<double>(removal[dim]) * removal[dim];
        }
        const double norm = std::sqrt(norm2);
        if (norm > 0) {
            float* axis = state.axes.data() + cluster * d;
            for (size_t dim = 0; dim < d; ++dim) {
                axis[dim] = static_cast<float>(removal[dim] / norm);
            }
        }
        const float retained = replace_mass ? 0.0F : state.mass[cluster];
        const float mass = retained + (alpha * count);
        const float weight = alpha * count / mass;
        float* centroid = state.centroids.data() + cluster * d;
        for (size_t dim = 0; dim < d; ++dim) {
            const float mean = sums[dim] / count;
            const float moved =
                weight == 1.0F ? mean : centroid[dim] + (weight * (mean - centroid[dim]));
            // float32 means of points on the bound can round past it.
            centroid[dim] = std::clamp(moved, -bound, bound);
        }
        state.mass[cluster] = mass;
    }
}

// Cost-based revival (Faiss's default): centroids whose removal cost R is at
// most zero or below kRemovalThreshold times the median move, cheapest first,
// to split the donors with the longest axes |U|, longest first. Pairs move in
// that order until the first whose donor's split gain kSplitGain * |U| does not
// exceed the candidate's R; a candidate with R <= 0 always moves. A split puts
// the donor and the candidate at c -/+ s u along the donor's unit axis u, with
// s = sqrt(2 |U| / (pi N)): the half-means of a Gaussian along u. They share the
// donor's halved mass and removal statistics. In the last iteration, both lose their
// pass sums and counts, so each closes from the vectors it receives after the
// split (Faiss's rule without closing handover).
size_t revive(EMeansState& state, bool last) {
    const size_t d = state.d;
    const size_t k = state.k;
    auto& costs = state.costs;
    auto& axis_norms = state.axis_norms;
    for (size_t cluster = 0; cluster < k; ++cluster) {
        const float* removal = state.removal.data() + cluster * (d + 1);
        costs[cluster] = removal[d];
        double norm2 = 0.0;
        for (size_t dim = 0; dim < d; ++dim) {
            norm2 += static_cast<double>(removal[dim]) * removal[dim];
        }
        axis_norms[cluster] = state.axis_scale * std::sqrt(norm2);
    }
    auto& sorted = state.sorted_costs;
    std::copy(costs.begin(), costs.end(), sorted.begin());
    const size_t middle = k / 2;
    std::nth_element(
        sorted.begin(), sorted.begin() + static_cast<std::ptrdiff_t>(middle), sorted.end()
    );
    double median = sorted[middle];
    if (k % 2 == 0) {
        median = (median +
                  *std::max_element(
                      sorted.begin(), sorted.begin() + static_cast<std::ptrdiff_t>(middle)
                  )) /
                 2.0;
    }
    const double threshold = kRemovalThreshold * median;

    auto& candidates = state.candidates;
    auto& donors = state.donors;
    candidates.clear();
    donors.clear();
    for (size_t cluster = 0; cluster < k; ++cluster) {
        if (costs[cluster] <= 0 || costs[cluster] < threshold) {
            candidates.push_back(cluster);
        } else if (state.mass[cluster] > 0) {
            donors.push_back(cluster);
        }
    }
    if (candidates.empty()) {
        return 0;
    }
    std::stable_sort(candidates.begin(), candidates.end(), [&](size_t a, size_t b) {
        return costs[a] < costs[b];
    });
    // Donors rank by their float32 axis length, as in the reference.
    std::stable_sort(donors.begin(), donors.end(), [&](size_t a, size_t b) {
        return static_cast<float>(axis_norms[a]) > static_cast<float>(axis_norms[b]);
    });
    size_t nsplit = 0;
    const size_t pairs = std::min(candidates.size(), donors.size());
    while (nsplit < pairs) {
        const double cost = costs[candidates[nsplit]];
        const double gain = kSplitGain * static_cast<float>(axis_norms[donors[nsplit]]);
        if (!(cost <= 0 || gain > cost)) {
            break;
        }
        ++nsplit;
    }

    // Donors and candidates are disjoint, so each split reads its donor's
    // state from before this check. Split coordinates stay within the bound
    // train() and assign() accept, so a trained model always assigns.
    const auto bound = static_cast<double>(max_coordinate_magnitude(d));
    for (size_t split = 0; split < nsplit; ++split) {
        const size_t source = donors[split];
        const size_t target = candidates[split];
        const double norm = axis_norms[source];
        const auto mass = static_cast<double>(state.mass[source]);
        const bool valid =
            norm > 0 && mass > 0 && std::isfinite(norm) && std::isfinite(mass);
        const double spread = valid ? std::sqrt(2.0 * (norm / mass) / kPi) : 0.0;
        float* donor = state.centroids.data() + source * d;
        float* child = state.centroids.data() + target * d;
        const float* axis = state.axes.data() + source * d;
        bool collapsed = true;
        for (size_t dim = 0; dim < d; ++dim) {
            const auto value = static_cast<double>(donor[dim]);
            const double offset = spread * static_cast<double>(axis[dim]);
            donor[dim] = static_cast<float>(std::clamp(value - offset, -bound, bound));
            child[dim] = static_cast<float>(std::clamp(value + offset, -bound, bound));
            collapsed = collapsed && donor[dim] == child[dim];
        }
        if (collapsed) {
            // Coincident copies; separate the child along one coordinate, toward
            // zero so it stays within the bound.
            child[0] = std::nextafter(
                child[0],
                child[0] > 0 ? -std::numeric_limits<float>::infinity()
                             : std::numeric_limits<float>::infinity()
            );
        }
        const float half = state.mass[source] / 2.0F;
        state.mass[source] = half;
        state.mass[target] = half;
        float* source_removal = state.removal.data() + source * (d + 1);
        float* target_removal = state.removal.data() + target * (d + 1);
        for (size_t dim = 0; dim <= d; ++dim) {
            source_removal[dim] /= 2.0F;
            target_removal[dim] = source_removal[dim];
        }
        std::copy_n(axis, d, state.axes.data() + target * d);
        if (last) {
            for (const size_t cluster : {source, target}) {
                state.pass_counts[cluster] = 0.0;
                std::fill_n(state.pass_sums.data() + cluster * d, d, 0.0F);
            }
        }
    }
    return nsplit;
}

// Closing means: centroids assigned during the last iteration become the mean of
// their last-iteration members; the others keep their positions.
void close_means(EMeansState& state, uint32_t num_workers) {
    const size_t d = state.d;
    const size_t k = state.k;
    const float bound = max_coordinate_magnitude(d);
    static_cast<void>(num_workers);
#pragma omp parallel for num_threads(num_workers) schedule(static)
    for (std::ptrdiff_t index = 0; index < static_cast<std::ptrdiff_t>(k); ++index) {
        const auto cluster = static_cast<size_t>(index);
        if (state.pass_counts[cluster] > 0) {
            const auto count = static_cast<float>(state.pass_counts[cluster]);
            for (size_t dim = 0; dim < d; ++dim) {
                // As in apply_statistics, keep rounded means within the bound.
                state.centroids[cluster * d + dim] =
                    std::clamp(state.pass_sums[cluster * d + dim] / count, -bound, bound);
            }
        }
    }
}

clustering::detail::QGGraphSettings graph_settings(const QGEMeansParameters& cp) {
    return {
        cp.max_degree,
        cp.ef_construction,
        cp.ef_search,
        cp.graph_build_iterations,
        cp.num_threads,
        cp.seed,
        METRIC_L2,
        0,
        kSearchResults};
}

void QGEAssignment::Worker::validate_parameters(
    size_t d, size_t k, const QGEMeansParameters& cp
) {
    clustering::detail::validate_graph_parameters(kName, d, k, graph_settings(cp));
}

QGEAssignment::Worker::Worker(
    size_t d, size_t k, const float* x, size_t n, uint32_t, const QGEMeansParameters& cp
)
    : data_(x)
    , assigner_(d, k, graph_settings(cp), kName)
    // Later passes and the final approximate assignment reread every row.
    , query_sums_(
          assigner_.padded_dim(),
          cp.niter > 1 || cp.final_assignment != FinalAssignmentMode::Exact
      ) {
    query_sums_.prepare(n);
}

void QGEAssignment::Worker::prepare(const float* centroids) {
    centroids_ = centroids;
    assigner_.rebuild_centroid_graph(centroids);
}

void QGEAssignment::Worker::refresh(const float* centroids) {
    centroids_ = centroids;
    assigner_.refresh_centroid_graph(centroids);
}

void QGEAssignment::Worker::assign_batch(
    const size_t* rows,
    size_t count,
    PID* assignments,
    float* distances,
    float* second_distances
) {
    assigner_.search_rows(
        centroids_,
        data_,
        count,
        rows,
        assignments,
        distances,
        second_distances,
        query_sums_
    );
}

void QGEAssignment::Worker::end_pass() { query_sums_.complete(); }

void QGEAssignment::Worker::store_model_state(ModelState& state) const {
    state.graph.clear();
    state.trained = true;
}

bool QGEAssignment::Worker::has_model_state(const ModelState& state, size_t) {
    return state.trained;
}

void QGEAssignment::Worker::assign_with_state(
    size_t d,
    size_t k,
    const float* centroids,
    const float* x,
    size_t n,
    uint32_t,
    const QGEMeansParameters& cp,
    const ModelState& state,
    PID* assignments,
    float* distances
) {
    state.graph.assign(
        d, k, centroids, graph_settings(cp), kName, x, n, assignments, distances
    );
}

// EMeans' noexcept moves move the model state member by member.
static_assert(
    std::is_nothrow_move_constructible_v<QGEAssignment::ModelState> &&
    std::is_nothrow_move_assignable_v<QGEAssignment::ModelState>
);

template <typename Parameters, typename Assignment>
EMeans<Parameters, Assignment>::EMeans(size_t d, size_t k, const Parameters& cp)
    : Parameters(cp), d(d), k(k) {
    validate_parameters();
}

// Class-template members defaulted outside the class are emitted by the explicit
// instantiation definition, also by MSVC; explicitly specialized members are not.
template <typename Parameters, typename Assignment>
EMeans<Parameters, Assignment>::EMeans(const EMeans& other) = default;

template <typename Parameters, typename Assignment>
EMeans<Parameters, Assignment>::EMeans(EMeans&& other) noexcept = default;

template <typename Parameters, typename Assignment>
EMeans<Parameters, Assignment>& EMeans<Parameters, Assignment>::operator=(
    const EMeans& other
) {
    // Copy, then move: member-wise assignment could fail after replacing some
    // members, and the moves cannot throw.
    if (this != &other) {
        EMeans copy(other);
        *this = std::move(copy);
    }
    return *this;
}

template <typename Parameters, typename Assignment>
EMeans<Parameters, Assignment>& EMeans<Parameters, Assignment>::operator=(
    EMeans&& other
) noexcept = default;

template <typename Parameters, typename Assignment>
EMeans<Parameters, Assignment>::~EMeans() = default;

template <typename Parameters, typename Assignment>
void EMeans<Parameters, Assignment>::train(size_t n, const float* x) {
    fit(n, x, true);
}

template <typename Parameters, typename Assignment>
void EMeans<Parameters, Assignment>::train_centroids(size_t n, const float* x) {
    fit(n, x, false);
}

template <typename Parameters, typename Assignment>
void EMeans<Parameters, Assignment>::assign(
    size_t n, const float* x, PID* point_assignments, float* point_distances
) const {
    using Worker = typename Assignment::Worker;
    validate_parameters();
    const uint32_t num_workers = resolved_num_workers();
    clustering::detail::assign_trained(
        Assignment::kName,
        Worker::has_model_state(model_state_, d),
        d,
        k,
        centroids,
        n,
        x,
        point_assignments,
        point_distances,
        num_workers,
        [&] { assign_points(n, x, num_workers, point_assignments, point_distances); }
    );
}

template <typename Parameters, typename Assignment>
void EMeans<Parameters, Assignment>::fit(size_t n, const float* x, bool assign_all) {
    using Worker = typename Assignment::Worker;
    validate_parameters();
    if (x == nullptr) {
        throw std::invalid_argument(std::string(Assignment::kName) + " x must not be null");
    }
    if (n < k) {
        throw std::invalid_argument(std::string(Assignment::kName) + " requires n >= k");
    }
    const uint32_t num_workers = resolved_num_workers();
    clustering::detail::validate_points(Assignment::kName, n, d, x, num_workers, "x");

    const Recipe recipe = resolve_recipe(n, k, niter, batch_size);
    if (verbose) {
        std::cout << Assignment::kName << " mini-batches of " << recipe.batch_size
                  << " training points\n";
    }
    Worker graph(d, k, x, n, num_workers, *this);
    EMeansState state;
    initialize(state, d, k, n, x, recipe.batch_size, seed);

    std::vector<clustering::KMeansIterationStats> stats;
    stats.reserve(niter);
    std::vector<size_t> order(n);
    std::vector<float> iteration_start(state.centroids.size());
    size_t step = 0;
    GraphSchedule schedule(recipe.total_steps, max_rebuild_gap);
    for (size_t iteration = 0; iteration < niter; ++iteration) {
        const bool last = iteration + 1 == niter;
        std::copy(state.centroids.begin(), state.centroids.end(), iteration_start.begin());
        start_iteration(state, last);
        std::iota(order.begin(), order.end(), size_t{0});
        std::mt19937_64 rng(iteration_seed(seed, iteration));
        std::shuffle(order.begin(), order.end(), rng);
        double objective = 0.0;
        size_t nsplit = 0;
        for (size_t begin = 0; begin < n; begin += recipe.batch_size) {
            const size_t rows = std::min(recipe.batch_size, n - begin);
            const size_t* batch = order.data() + begin;
            if (schedule.rebuild_due(step)) {
                graph.prepare(state.centroids.data());
                schedule.rebuilt(step);
            } else {
                graph.refresh(state.centroids.data());
            }
            graph.assign_batch(
                batch,
                rows,
                state.batch_assignments.data(),
                state.batch_distances.data(),
                state.batch_second_distances.data()
            );
            objective += accumulate(state, x, batch, rows, num_workers);
            apply_statistics(
                state,
                scheduled_alpha(recipe.alpha0, step, recipe.total_steps),
                last,
                num_workers
            );
            if (schedule.revive_after(step)) {
                nsplit += revive(state, last);
            }
            ++step;
        }
        graph.end_pass();
        if (last) {
            close_means(state, num_workers);
        }
        double shift = 0.0;
        for (size_t cluster = 0; cluster < k; ++cluster) {
            shift += clustering::detail::euclidean_sqr_f64(
                state.centroids.data() + cluster * d,
                iteration_start.data() + cluster * d,
                d
            );
        }
        stats.push_back({iteration + 1, objective, shift, nsplit});
        if (verbose) {
            std::cout << Assignment::kName << " iteration " << iteration + 1 << "/" << niter
                      << " | objective=" << objective << " | shift=" << shift
                      << " | splits=" << nsplit << '\n';
        }
    }

    std::vector<PID> final_assignments;
    std::vector<float> final_distances;
    double objective = 0.0;
    if (assign_all) {
        final_assignments.resize(n);
        final_distances.resize(n);
        // The approximate pass reuses the training assignment and its state.
        clustering::detail::assign_with_mode(
            final_assignment,
            x,
            state.centroids.data(),
            n,
            d,
            k,
            false,
            num_workers,
            final_assignments.data(),
            final_distances.data(),
            [&] {
                graph.prepare(state.centroids.data());
                graph.assign_batch(
                    nullptr, n, final_assignments.data(), final_distances.data(), nullptr
                );
            }
        );
        objective = std::accumulate(final_distances.begin(), final_distances.end(), 0.0);
    }

    // Commit: the previous results stay intact if anything above throws.
    centroids.swap(state.centroids);
    assignments.swap(final_assignments);
    distances.swap(final_distances);
    iteration_stats.swap(stats);
    final_obj = objective;
    graph.store_model_state(model_state_);
}

template <typename Parameters, typename Assignment>
void EMeans<Parameters, Assignment>::assign_points(
    size_t n,
    const float* x,
    uint32_t num_workers,
    PID* point_assignments,
    float* point_distances
) const {
    using Worker = typename Assignment::Worker;
    clustering::detail::assign_with_mode(
        final_assignment,
        x,
        centroids.data(),
        n,
        d,
        k,
        false,
        num_workers,
        point_assignments,
        point_distances,
        [&] {
            Worker::assign_with_state(
                d,
                k,
                centroids.data(),
                x,
                n,
                num_workers,
                *this,
                model_state_,
                point_assignments,
                point_distances
            );
        }
    );
}

template <typename Parameters, typename Assignment>
void EMeans<Parameters, Assignment>::validate_parameters() const {
    using Worker = typename Assignment::Worker;
    clustering::detail::validate_common_parameters(
        Assignment::kName, d, k, niter, "niter", num_threads, final_assignment
    );
    if (max_rebuild_gap == 0) {
        throw std::invalid_argument(
            std::string(Assignment::kName) + " max_rebuild_gap must be positive"
        );
    }
    Worker::validate_parameters(d, k, *this);
}

template <typename Parameters, typename Assignment>
uint32_t EMeans<Parameters, Assignment>::resolved_num_workers() const {
    return static_cast<uint32_t>(resolve_num_threads(num_threads));
}

template class EMeans<QGEMeansParameters, QGEAssignment>;

}  // namespace detail

QGEMeans::QGEMeans(size_t d, size_t k) : QGEMeans(d, k, QGEMeansParameters{}) {}

QGEMeans::QGEMeans(size_t d, size_t k, const QGEMeansParameters& cp) : Base(d, k, cp) {}

QGEMeans::QGEMeans(const QGEMeans& other) = default;
QGEMeans::QGEMeans(QGEMeans&& other) noexcept = default;
QGEMeans& QGEMeans::operator=(const QGEMeans& other) = default;
QGEMeans& QGEMeans::operator=(QGEMeans&& other) noexcept = default;
QGEMeans::~QGEMeans() = default;

}  // namespace rabitqlib::qgemeans
