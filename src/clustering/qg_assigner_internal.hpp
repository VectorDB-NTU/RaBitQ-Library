#pragma once

#include <algorithm>
#include <cstddef>
#include <vector>

#include "rabitqlib/clustering/detail/qg_assigner.hpp"

namespace rabitqlib::clustering::detail {

// A cached graph: its centroids, the settings it was built with, and an assigner
// that only searches it.
struct CentroidGraphCache::Entry {
    std::vector<float> centroids;
    QGGraphSettings settings;
    QGAssigner assigner;

    Entry(
        size_t d,
        size_t k,
        const float* source,
        const QGGraphSettings& graph,
        const char* component
    )
        : centroids(source, source + k * d)
        , settings(graph)
        , assigner(d, k, graph, component) {
        // The builder borrows this copy, so it is freed only after the build.
        assigner.rebuild_centroid_graph(centroids.data());
        assigner.release_build_state();
    }

    [[nodiscard]] bool matches(
        size_t d, size_t k, const float* source, const QGGraphSettings& graph
    ) const {
        return centroids.size() == k * d &&
               std::equal(centroids.begin(), centroids.end(), source) && settings == graph;
    }
};

}  // namespace rabitqlib::clustering::detail
