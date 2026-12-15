#pragma once

// Library-private parts of the mini-batch e-means algorithm in emeans.hpp. The
// functions are defined in qgemeans.cpp, which compiles with -ffp-contract=off;
// keep them out of line, so no other source emits a differently rounded copy.

#include <cstddef>
#include <cstdint>
#include <random>
#include <vector>

#include "rabitqlib/index/types.hpp"

namespace rabitqlib::qgemeans::detail {

constexpr double kAlphaMinFactor = 0.1;
constexpr size_t kReviveEvery = 5;
// Fraction of the mini-batches that rebuild the centroid graph every time before
// rebuilds are spaced out.
constexpr double kRebuildWarmup = 0.25;
constexpr float kInitialMass = 1.0F / 65536.0F;
// Cost-based revival: a centroid may move when its removal cost R, the EMA of
// d2 - d1 over its vectors, is at most zero or below kRemovalThreshold times the
// median, and only if its donor's split gain kSplitGain * |U| exceeds R.
constexpr double kRemovalThreshold = 0.3;
constexpr double kBatchC = 0.035134;
constexpr double kBatchK = 0.134749;
constexpr double kBatchN = 0.876473;
constexpr double kBatchT = 0.813344;
constexpr double kAlphaC = 0.8244;
constexpr double kAlphaK = -0.4617;
constexpr double kAlphaB = 0.9003;
constexpr double kAlphaN = -0.4498;
constexpr double kAlphaT = -0.1057;
constexpr double kPi = 3.14159265358979323846;
constexpr double kSplitGain = 2.0 / kPi;

struct Recipe {
    size_t batch_size;
    double alpha0;
    size_t steps_per_iteration;
    size_t total_steps;
};

// Nearest power of two to value, 1 below 1.
[[nodiscard]] size_t round_power_of_two(double value);

// Requires n >= 1 and niter >= 1.
[[nodiscard]] Recipe resolve_recipe(size_t n, size_t k, size_t niter, size_t batch_size);

[[nodiscard]] double scheduled_alpha(double alpha0, size_t step, size_t total_steps);

// Mini-batches between centroid-graph rebuilds at step: 1 for the first
// kRebuildWarmup of the run, then growing linearly to max_gap at the end.
[[nodiscard]] size_t rebuild_gap(size_t step, size_t total_steps, size_t max_gap);

// Chooses, before each step, between rebuilding and refreshing the assignment
// graph, and runs revival every kReviveEvery steps. A refresh keeps the graph's
// edges, which cannot follow the long moves of revival, so a due revival waits
// until the step before the next rebuild, or the last step, after which the final
// assignment builds a fresh graph. With max_gap 1 every step rebuilds and revival
// is never delayed.
class GraphSchedule {
   public:
    GraphSchedule(size_t total_steps, size_t max_gap);

    [[nodiscard]] bool rebuild_due(size_t step) const;

    void rebuilt(size_t step);

    // Called after step's update; true when revival should run now.
    [[nodiscard]] bool revive_after(size_t step);

   private:
    size_t total_steps_;
    size_t max_gap_;
    size_t last_rebuild_ = 0;
    bool revival_pending_ = false;
};

// A pass seed equal to the initialization seed moves by the golden-ratio
// constant, so a pass never replays the initialization draw.
[[nodiscard]] uint32_t iteration_seed(uint64_t seed, uint64_t iteration);

// Uniform double in (0, 1) from 53 random bits, so the axis draws do not depend on
// the standard library. The initial rows and pass orders use std distributions,
// so results are reproducible for one toolchain only.
[[nodiscard]] double open_uniform(std::mt19937_64& rng);

// Training state of one fit. removal holds k rows [U / axis_scale | R]: the Oja
// long-axis sums U and the removal cost R, the EMA of d2 - d1 over each
// centroid's vectors. The batch_* inputs are filled by the caller's assignment of
// each mini-batch; the vectors after split_rng are scratch reused across
// mini-batches.
struct EMeansState {
    size_t d = 0;
    size_t k = 0;
    std::vector<float> centroids;
    std::vector<float> mass;
    std::vector<double> pass_counts;
    std::vector<float> pass_sums;
    std::vector<float> removal;
    std::vector<float> axes;
    double axis_scale = 1.0;
    std::vector<float> batch_sums;
    std::vector<float> batch_counts;
    std::vector<float> batch_removal;
    std::vector<PID> batch_assignments;
    std::vector<float> batch_distances;
    std::vector<float> batch_second_distances;
    std::vector<size_t> offsets;
    std::vector<size_t> members;
    std::vector<double> cluster_objectives;
    std::mt19937_64 split_rng;
    std::vector<size_t> cursor;
    std::vector<double> costs;
    std::vector<double> axis_norms;
    std::vector<size_t> candidates;
    std::vector<size_t> donors;
    std::vector<double> sorted_costs;
};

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
);

// Starts a pass: resets the pass counts, and in the last pass the pass sums that
// close the means.
void start_iteration(EMeansState& state, bool last);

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
);

// Algorithm 1, line 8: mass' = (1 - alpha) mass + alpha count, and each
// centroid moves toward its batch mean by alpha count / mass'. The removal
// statistics take the same step: R' = (1 - alpha) R + alpha R_batch, and U
// decays through the shared axis_scale while each assigned centroid adds its
// batch term and renews its unit axis U / |U| (Oja's rule).
void apply_statistics(
    EMeansState& state, double alpha_value, bool last, uint32_t num_workers
);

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
[[nodiscard]] size_t revive(EMeansState& state, bool last);

// Closing means: centroids assigned during the last iteration become the mean of
// their last-iteration members; the others keep their positions.
void close_means(EMeansState& state, uint32_t num_workers);

}  // namespace rabitqlib::qgemeans::detail
