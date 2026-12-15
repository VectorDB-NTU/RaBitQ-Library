#pragma once

#include <cstddef>
#include <cstdint>

#include "qg_assigner_internal.hpp"
#include "rabitqlib/clustering/qgemeans.hpp"
#include "rabitqlib/index/types.hpp"

namespace rabitqlib::qgemeans::detail {

// Centroids each search returns: the nearest centroid labels the vector, and the
// second gives the removal cost of cost-based revival.
constexpr uint32_t kSearchResults = 2;

[[nodiscard]] clustering::detail::QGGraphSettings graph_settings(
    const QGEMeansParameters& cp
);

// SymphonyQG assignment for EMeans: a raw-vector graph over the current centroids,
// rebuilt by every prepare(), moved to them with its edges kept by every refresh(),
// and searched for each row's two nearest centroids, without hints. The query-sum
// cache is filled during the first pass, which visits every row once, and reused
// afterwards. assign() searches a cached graph over the final centroids.
// assign_batch labels rows[i] (row i when rows is null) of the training x with the
// nearest prepared centroid it finds, which a graph search may miss and whose ties
// it breaks in no fixed order, and returns exact squared L2 distances to that
// centroid and, when second_distances is non-null, to the second one found;
// infinity when the assignment finds only one centroid. Revival reads
// second - first as each vector's removal cost.
// prepare() and refresh() may borrow the centroids until the next prepare() or
// refresh(); refresh() requires an earlier prepare().
class QGEAssignment::Worker {
    const float* data_;
    const float* centroids_ = nullptr;
    clustering::detail::QGAssigner assigner_;
    clustering::detail::QuerySumCache query_sums_;

   public:
    static void validate_parameters(size_t d, size_t k, const QGEMeansParameters& cp);

    Worker(
        size_t d, size_t k, const float* x, size_t n, uint32_t, const QGEMeansParameters& cp
    );

    void prepare(const float* centroids);

    void refresh(const float* centroids);

    void assign_batch(
        const size_t* rows,
        size_t count,
        PID* assignments,
        float* distances,
        float* second_distances
    );

    // Every row has been searched once, so its query sum is cached.
    void end_pass();

    void store_model_state(ModelState& state) const;

    [[nodiscard]] static bool has_model_state(const ModelState& state, size_t);

    // Requires validated inputs and centroids. Reuses the cached centroid graph.
    static void assign_with_state(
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
    );
};

}  // namespace rabitqlib::qgemeans::detail
