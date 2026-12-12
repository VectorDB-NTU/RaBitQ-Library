#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <limits>
#include <vector>

#include "rabitqlib/clustering/detail/kmeans.hpp"
#include "rabitqlib/clustering/qgemeans.hpp"
#include "rabitqlib/clustering/qgkmeans.hpp"
#include "rabitqlib/clustering/rabitqkmeans.hpp"
#include "rabitqlib/core/detail/eigen.hpp"  // the exported alignment limits checked below
#include "rabitqlib/index/ivf/types.hpp"
#include "rabitqlib/index/ivf_index.hpp"
#include "rabitqlib/index/symqg_index.hpp"
#include "rabitqlib/index/types.hpp"
#include "rabitqlib/utils/cpu_features.hpp"

static_assert(EIGEN_DEFAULT_ALIGN_BYTES == 64);
static_assert(EIGEN_MAX_STATIC_ALIGN_BYTES == 64);

namespace {
constexpr size_t kDimension = 65;
constexpr size_t kPoints = 67;

// Use public results and an independent scalar reference. Checks must also run
// in Release builds, where assert() would be disabled.
template <typename Model>
bool check_clustering(Model& model, const std::vector<float>& data) {
    model.train(kPoints, data.data());
    if (model.centroids.size() != model.k * kDimension ||
        model.assignments.size() != kPoints || model.distances.size() != kPoints ||
        model.iteration_stats.empty()) {
        return false;
    }
    for (float value : model.centroids) {
        if (!std::isfinite(value)) {
            return false;
        }
    }
    double objective = 0;
    for (size_t point = 0; point < kPoints; ++point) {
        if (model.assignments[point] >= model.k) {
            return false;
        }
        double nearest = std::numeric_limits<double>::infinity();
        double selected = 0;
        for (size_t cluster = 0; cluster < model.k; ++cluster) {
            double distance = 0;
            for (size_t dim = 0; dim < kDimension; ++dim) {
                const double delta = static_cast<double>(data[point * kDimension + dim]) -
                                     model.centroids[cluster * kDimension + dim];
                distance += delta * delta;
            }
            nearest = std::min(nearest, distance);
            if (cluster == model.assignments[point]) {
                selected = distance;
            }
        }
        const double tolerance = 1e-4 * std::max(1.0, nearest);
        if (!(std::abs(selected - nearest) <= tolerance) ||
            !(std::abs(model.distances[point] - selected) <= tolerance)) {
            return false;
        }
        objective += selected;
    }
    return std::abs(model.final_obj - objective) <= 1e-4 * std::max(1.0, objective);
}
}  // namespace

int main() {
    const auto& features = rabitqlib::cpu::features();
    if (features.avx512vpopcntdq && !features.avx512f) {
        return 1;
    }
    std::vector<float> data(kPoints * kDimension);
    for (size_t i = 0; i < data.size(); ++i) {
        data[i] = std::sin(static_cast<float>(i) * 0.17F);
    }

    rabitqlib::qgkmeans::QGKMeansParameters graph_parameters;
    graph_parameters.niter = 2;
    graph_parameters.num_threads = 2;
    graph_parameters.ef_construction = 33;
    graph_parameters.ef_search = 33;
    graph_parameters.final_assignment = rabitqlib::clustering::FinalAssignmentMode::Exact;
    rabitqlib::qgkmeans::QGKMeans graph(kDimension, 33, graph_parameters);
    if (!check_clustering(graph, data)) {
        std::cerr << "Installed QGKMeans returned invalid clustering results\n";
        return 1;
    }

    rabitqlib::qgemeans::QGEMeansParameters emeans_parameters;
    emeans_parameters.niter = 2;
    emeans_parameters.num_threads = 2;
    emeans_parameters.ef_construction = 33;
    emeans_parameters.ef_search = 33;
    emeans_parameters.final_assignment = rabitqlib::clustering::FinalAssignmentMode::Exact;
    rabitqlib::qgemeans::QGEMeans emeans(kDimension, 33, emeans_parameters);
    if (!check_clustering(emeans, data)) {
        std::cerr << "Installed QGEMeans returned invalid clustering results\n";
        return 1;
    }

    rabitqlib::rabitqkmeans::RaBitQKMeansParameters flat_parameters;
    flat_parameters.niter = 2;
    flat_parameters.num_threads = 2;
    flat_parameters.final_assignment = rabitqlib::clustering::FinalAssignmentMode::Exact;
    rabitqlib::rabitqkmeans::RaBitQKMeans flat(kDimension, 4, flat_parameters);
    if (!check_clustering(flat, data)) {
        std::cerr << "Installed RaBitQKMeans returned invalid clustering results\n";
        return 1;
    }

    // Exercise the compiled IVF and SymphonyQG implementations through the supported
    // classes: a batch search must return what searching each query alone does.
    std::vector<rabitqlib::Id> ids(kPoints);
    std::vector<float> distances(kPoints);
    rabitqlib::IvfOptions ivf_options;
    ivf_options.nbits = 4;
    ivf_options.routing = rabitqlib::ivf::Routing::FlatRaBitQ;
    ivf_options.seed = 3;
    rabitqlib::IvfIndex ivf(kDimension, flat.k, ivf_options);
    if (ivf.routing() != rabitqlib::ivf::Routing::FlatRaBitQ) {
        std::cerr << "Installed IvfIndex did not preserve explicit centroid routing\n";
        return 1;
    }
    ivf.set_centroids(flat.centroids.data(), 2);
    rabitqlib::AddOptions add_options;
    add_options.cluster_ids = flat.assignments.data();
    add_options.num_threads = 2;
    ivf.add(data.data(), kPoints, add_options);
    rabitqlib::IvfSearchOptions ivf_search;
    ivf_search.nprobe = flat.k;
    ivf_search.num_threads = 2;
    ivf.search(data.data(), kPoints, 1, ids.data(), distances.data(), ivf_search);
    for (size_t i = 0; i < kPoints; ++i) {
        rabitqlib::Id id = 0;
        float distance = 0;
        ivf.search(data.data() + i * kDimension, 1, 1, &id, &distance, ivf_search);
        if (ids[i] != id || distances[i] != distance) {
            std::cerr << "Installed IvfIndex batch and single-query results differ\n";
            return 1;
        }
    }

    rabitqlib::SymqgOptions symqg_options;
    symqg_options.ef_construction = 64;
    symqg_options.seed = 3;
    rabitqlib::SymqgIndex symqg(kDimension, symqg_options);
    symqg.add(data.data(), kPoints, 2);
    rabitqlib::GraphSearchOptions graph_search;
    graph_search.ef_search = 64;
    graph_search.num_threads = 2;
    symqg.search(data.data(), kPoints, 1, ids.data(), distances.data(), graph_search);
    for (size_t i = 0; i < kPoints; ++i) {
        rabitqlib::Id id = 0;
        float distance = 0;
        symqg.search(data.data() + i * kDimension, 1, 1, &id, &distance, graph_search);
        if (ids[i] != id || distances[i] != distance) {
            std::cerr << "Installed SymqgIndex batch and single-query results differ\n";
            return 1;
        }
    }
    return 0;
}
