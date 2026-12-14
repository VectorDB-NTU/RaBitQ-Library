#include <cstddef>
#include <random>
#include <vector>

#include "rabitqlib/index/hnsw_index.hpp"

// The supported HNSW API compiles and works from its installed header, without k-means or
// any implementation header; the HNSW class behind it is library-private since 0.10.
int hnsw_index_header_smoke() {
    constexpr size_t kDim = 64;
    constexpr size_t kNumPoints = 40;
    std::mt19937 rng(1);
    std::normal_distribution<float> normal;
    std::vector<float> data(kNumPoints * kDim);
    for (auto& value : data) {
        value = normal(rng);
    }
    rabitqlib::HnswOptions options;
    options.num_clusters = 2;
    options.seed = 3;
    rabitqlib::HnswIndex index(kDim, options);
    const rabitqlib::Id first = index.add(data.data(), kNumPoints);
    std::vector<rabitqlib::Id> ids(kNumPoints + 1);
    index.search(data.data(), 1, ids.size(), ids.data(), nullptr);
    return first == 0 && index.num_points() == kNumPoints && ids.back() == rabitqlib::kNoId
               ? 0
               : 1;
}
