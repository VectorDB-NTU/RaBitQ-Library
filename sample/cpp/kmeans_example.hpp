#pragma once

#include <charconv>
#include <cstddef>
#include <iostream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <type_traits>
#include <utility>

#include "vecs_example.hpp"

namespace kmeans_example {

// True for parameter types with a spherical field, which take an l2|ip argument.
template <typename Parameters, typename = void>
struct HasSpherical : std::false_type {};
template <typename Parameters>
struct HasSpherical<
    Parameters,
    std::void_t<decltype(std::declval<Parameters&>().spherical)>> : std::true_type {};

template <typename KMeans, typename Parameters>
int cluster_file(int argc, char** argv) {
    constexpr bool kMetric = HasSpherical<Parameters>::value;
    if (argc != 5 && !(kMetric && argc == 6)) {
        std::cerr << "Usage: " << argv[0]
                  << " <data.fvecs> <num_clusters> <centroids.fvecs> <labels.ivecs>"
                  << (kMetric ? " [l2|ip]" : "") << '\n'
                  << "Without arguments, run a synthetic clustering demo.\n";
        return 1;
    }
    const std::string count(argv[2]);
    size_t num_clusters = 0;
    const auto parsed =
        std::from_chars(count.data(), count.data() + count.size(), num_clusters);
    if (parsed.ec != std::errc{} || parsed.ptr != count.data() + count.size() ||
        num_clusters == 0) {
        throw std::invalid_argument("num_clusters must be a positive integer");
    }
    const std::string metric = argc == 6 ? argv[5] : "l2";
    if (metric != "l2" && metric != "ip") {
        throw std::invalid_argument(
            "metric must be l2 or ip; ip requires normalized input"
        );
    }

    const auto data = vecs_example::read_vecs<float>(argv[1]);
    Parameters parameters;
    if constexpr (kMetric) {
        parameters.spherical = metric == "ip";
    }
    parameters.final_assignment = decltype(parameters.final_assignment)::Exact;
    parameters.verbose = true;
    KMeans clustering(data.cols, num_clusters, parameters);
    clustering.train(data.rows, data.data());

    vecs_example::write_vecs(argv[3], clustering.centroids.data(), num_clusters, data.cols);
    vecs_example::write_vecs(argv[4], clustering.assignments.data(), data.rows, 1);
    std::cout << "Completed " << clustering.iteration_stats.size()
              << " iterations; final objective=" << clustering.final_obj << '\n';
    return 0;
}

}  // namespace kmeans_example
