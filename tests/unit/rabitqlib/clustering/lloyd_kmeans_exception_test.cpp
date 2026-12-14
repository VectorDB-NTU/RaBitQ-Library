#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

#include "lloyd_kmeans_internal.hpp"  // IWYU pragma: keep (members for this policy)
#include "rabitqlib/clustering/detail/kmeans.hpp"
#include "rabitqlib/clustering/qgkmeans.hpp"
#include "rabitqlib/index/types.hpp"
#include "rabitqlib/utils/space.hpp"

namespace rabitqlib::clustering::detail {
namespace {
// Counts calls and selects the one that throws. Owned by the test.
struct FailurePlan {
    size_t training_calls = 0;
    size_t fail_training_call = 0;  // 1-based; 0 never fails.
    bool fail_final_assign = false;
    bool fail_state_assign = false;
};

struct FailingParameters : qgkmeans::QGKMeansParameters {
    FailurePlan* plan = nullptr;
};

// Exact squared L2 distance to every centroid, keeping the lowest ID on ties.
void assign_exact(
    size_t d,
    size_t k,
    const float* centroids,
    const float* x,
    size_t n,
    float bias,
    PID* assignments,
    float* distances
) {
    for (size_t point = 0; point < n; ++point) {
        float best = std::numeric_limits<float>::infinity();
        for (size_t cluster = 0; cluster < k; ++cluster) {
            const float distance =
                euclidean_sqr<float>(x + point * d, centroids + cluster * d, d);
            if (distance < best) {
                best = distance;
                assignments[point] = static_cast<PID>(cluster);
            }
        }
        distances[point] = best + bias;
    }
}

struct FailingAssignment {
    static constexpr const char* kName = "FailingAssignment";

    // The stored training size biases assign() distances, so a replaced model
    // state is visible in assign() results.
    struct ModelState {
        size_t points = 0;
    };

    class Worker {
        size_t dim_;
        size_t clusters_;
        const float* data_;
        size_t points_;
        FailurePlan* plan_;

       public:
        static void validate_parameters(size_t, const FailingParameters&) {}

        Worker(
            size_t d,
            size_t k,
            const float* x,
            size_t n,
            uint32_t,
            const FailingParameters& parameters
        )
            : dim_(d), clusters_(k), data_(x), points_(n), plan_(parameters.plan) {}

        void assign(
            const float* centroids, PID* assignments, float* distances, bool final = false
        ) {
            if (!final && ++plan_->training_calls == plan_->fail_training_call) {
                throw std::runtime_error("injected training failure");
            }
            if (final && plan_->fail_final_assign) {
                throw std::runtime_error("injected final assignment failure");
            }
            assign_exact(
                dim_, clusters_, centroids, data_, points_, 0, assignments, distances
            );
        }

        void store_model_state(ModelState& state) const { state.points = points_; }
        static bool has_model_state(const ModelState& state, size_t) {
            return state.points != 0;
        }
        static void assign_with_state(
            size_t d,
            size_t k,
            const float* centroids,
            const float* x,
            size_t n,
            uint32_t,
            const FailingParameters& parameters,
            const ModelState& state,
            PID* assignments,
            float* distances
        ) {
            if (parameters.plan->fail_state_assign) {
                throw std::runtime_error("injected final assignment failure");
            }
            assign_exact(
                d,
                k,
                centroids,
                x,
                n,
                static_cast<float>(state.points),
                assignments,
                distances
            );
        }
    };
};

using FailingKMeans = LloydKMeans<FailingParameters, FailingAssignment>;

std::vector<float> gaussian_points(size_t n, size_t d, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> normal;
    std::vector<float> points(n * d);
    for (float& value : points) {
        value = normal(rng);
    }
    return points;
}

TEST(LloydKMeansExceptionTest, FailedRefitKeepsPreviousModel) {
    constexpr size_t kDim = 64, kClusters = 4, kFirstPoints = 64, kSecondPoints = 96;
    const auto first = gaussian_points(kFirstPoints, kDim, 1);
    const auto second = gaussian_points(kSecondPoints, kDim, 2);
    enum class Stage { TrainingIteration, FinalAssignment, SampledFinalAssignment };
    for (bool assign_all : {true, false}) {
        for (Stage stage :
             {Stage::TrainingIteration,
              Stage::FinalAssignment,
              Stage::SampledFinalAssignment}) {
            // train_centroids() performs no final assignment.
            if (!assign_all && stage != Stage::TrainingIteration) {
                continue;
            }
            SCOPED_TRACE(
                ::testing::Message() << assign_all << '/' << static_cast<int>(stage)
            );
            FailurePlan plan;
            FailingParameters parameters;
            parameters.plan = &plan;
            parameters.niter = 4;
            parameters.num_threads = 1;
            parameters.min_points_per_centroid = 1;
            parameters.final_assignment = FinalAssignmentMode::Approximate;
            FailingKMeans model(kDim, kClusters, parameters);
            const auto fit = [&](size_t n, const float* x) {
                if (assign_all) {
                    model.train(n, x);
                } else {
                    model.train_centroids(n, x);
                }
            };
            fit(kFirstPoints, first.data());

            const auto centroids = model.centroids;
            const auto assignments = model.assignments;
            const auto distances = model.distances;
            const auto stats = model.iteration_stats;
            const double final_obj = model.final_obj;
            std::vector<PID> probe_assignments(kSecondPoints);
            std::vector<float> probe_distances(kSecondPoints);
            model.assign(
                kSecondPoints,
                second.data(),
                probe_assignments.data(),
                probe_distances.data()
            );

            plan = FailurePlan{};
            if (stage == Stage::TrainingIteration) {
                // The second iteration follows a centroid update of this fit.
                plan.fail_training_call = 2;
            } else if (stage == Stage::FinalAssignment) {
                // Without sampling, the final pass reuses the training assigner.
                plan.fail_final_assign = true;
            } else {
                // Sample 32 of 96 points, so the final pass uses assign_with_state.
                model.max_points_per_centroid = 8;
                plan.fail_state_assign = true;
            }
            EXPECT_THROW(fit(kSecondPoints, second.data()), std::runtime_error);
            plan = FailurePlan{};

            EXPECT_EQ(model.centroids, centroids);
            EXPECT_EQ(model.assignments, assignments);
            EXPECT_EQ(model.distances, distances);
            EXPECT_EQ(model.final_obj, final_obj);
            EXPECT_EQ(model.iteration_stats.size(), stats.size());
            for (size_t i = 0; i < std::min(stats.size(), model.iteration_stats.size());
                 ++i) {
                EXPECT_EQ(model.iteration_stats[i].obj, stats[i].obj);
                EXPECT_EQ(model.iteration_stats[i].shift, stats[i].shift);
            }
            std::vector<PID> after_assignments(kSecondPoints);
            std::vector<float> after_distances(kSecondPoints);
            model.assign(
                kSecondPoints,
                second.data(),
                after_assignments.data(),
                after_distances.data()
            );
            EXPECT_EQ(after_assignments, probe_assignments);
            EXPECT_EQ(after_distances, probe_distances);
        }
    }
}
}  // namespace
}  // namespace rabitqlib::clustering::detail
