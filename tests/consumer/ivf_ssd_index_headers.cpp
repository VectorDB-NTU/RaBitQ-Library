#include <unistd.h>

#include <cstddef>
#include <filesystem>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "rabitqlib/index/ivf_ssd_index.hpp"

// The supported IVF-SSD API compiles and works without implementation, vendor or libaio
// headers and links through the ivf_ssd component.
int main() {
    constexpr size_t kDim = 64;
    constexpr size_t kNumPoints = 200;
    constexpr size_t kNumClusters = 4;
    std::mt19937 rng(1);
    std::normal_distribution<float> normal;
    std::vector<float> data(kNumPoints * kDim);
    for (auto& value : data) {
        value = normal(rng);
    }
    rabitqlib::IvfSsdOptions options;
    options.nbits = 32;
    options.routing = rabitqlib::ivf_ssd::Routing::Flat;
    options.seed = 3;
    rabitqlib::IvfSsdIndex index(kDim, kNumClusters, options);
    index.cp().niter = 3;
    const rabitqlib::Id first = index.add(data.data(), kNumPoints);
    const std::filesystem::path directory =
        std::filesystem::temp_directory_path() /
        ("rabitqlib-ivf-ssd-consumer-" + std::to_string(::getpid()));
    std::filesystem::create_directories(directory);
    const std::string path = (directory / "index").string();
    index.save(path.c_str());
    const rabitqlib::IvfSsdIndex loaded = rabitqlib::IvfSsdIndex::load(path.c_str());
    rabitqlib::IvfSsdSearchOptions search_options;
    search_options.nprobe = kNumClusters;
    std::vector<rabitqlib::Id> ids(kNumPoints + 1);
    std::vector<float> distances(kNumPoints + 1);
    loaded.search(data.data(), 1, ids.size(), ids.data(), distances.data(), search_options);
    std::filesystem::remove_all(directory);
    // Raw vectors give exact distances: the query is point 0.
    if (first != 0 || loaded.num_points() != kNumPoints || ids[0] != 0 ||
        distances[0] != 0.0F || ids.back() != rabitqlib::kNoId) {
        std::cerr << "Installed IvfSsdIndex returned unexpected results\n";
        return 1;
    }
    return 0;
}
