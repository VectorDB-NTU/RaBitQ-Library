#include <cstddef>
#include <iostream>
#include <random>
#include <vector>

#include "rabitqlib/index/ivf_index.hpp"

int main() {
    constexpr size_t kDim = 64, kNumPoints = 500, kNumQueries = 5, kTopK = 10;
    std::mt19937 rng(42);
    std::normal_distribution<float> normal;
    std::vector<float> data(kNumPoints * kDim), queries(kNumQueries * kDim);
    for (float& value : data) {
        value = normal(rng);
    }
    for (float& value : queries) {
        value = normal(rng);
    }

    rabitqlib::IvfIndex index(kDim, 5);  // squared L2 by default
    index.add(data.data(), kNumPoints);  // the first add learns 5 centroids from data

    std::vector<rabitqlib::Id> ids(kNumQueries * kTopK);
    std::vector<float> distances(kNumQueries * kTopK);
    rabitqlib::IvfSearchOptions options;
    options.nprobe = 5;  // probe all 5 clusters
    index.search(queries.data(), kNumQueries, kTopK, ids.data(), distances.data(), options);

    for (size_t i = 0; i < kNumQueries; ++i) {
        std::cout << "query " << i << ": nearest ID " << ids[i * kTopK] << ", distance "
                  << distances[i * kTopK] << '\n';
    }
}
