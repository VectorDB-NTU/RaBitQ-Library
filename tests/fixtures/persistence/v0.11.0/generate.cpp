// Build only against the pinned v0.11.0 source, never the current checkout. Writes the
// IVF-SSD files of index format 2, a main file and its .ssd companion per case, as their
// first release wrote them. The other index types are covered by the v0.10.0 set.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <ios>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "rabitqlib/core/metric.hpp"
#include "rabitqlib/core/types.hpp"
#include "rabitqlib/index/ivf_ssd/types.hpp"
#include "rabitqlib/index/ivf_ssd_index.hpp"
#include "rabitqlib/index/types.hpp"

namespace {
using namespace rabitqlib;

// Cluster sizes 0, 1, 32 and 97. Query q lies near the centroid of cluster q + 1.
constexpr size_t kCount = 130, kDim = 100, kClusters = 4, kQueries = 3;
constexpr uint32_t kSeed = 42;

struct Case {
    const char* name;
    size_t nbits;
    MetricType metric;
    ivf_ssd::Routing routing;
    size_t mem_dim;  // of 128 padded dimensions
};

// Values are multiples of 1/256, or whole numbers from 0 to 255 for uint8 points.
template <typename T>
void write_case(const std::filesystem::path& directory, const Case& c, bool whole) {
    uint32_t state = 713;
    const auto next = [&state] {
        state = state * 1664525U + 1013904223U;
        return static_cast<int>((state >> 8) % 2001) - 1000;
    };
    const auto coordinate = [&](float center, int divisor) {
        const int value = next() / divisor;
        return whole ? std::clamp(center + static_cast<float>(value), 0.0F, 255.0F)
                     : center + (static_cast<float>(value) / 256.0F);
    };
    std::vector<float> centroids(kClusters * kDim);
    for (float& value : centroids) {
        value = whole ? coordinate(128.0F, 12) : coordinate(0.0F, 1);
    }
    std::vector<PID> clusters(kCount, 3);
    clusters[0] = 1;
    std::fill(clusters.begin() + 1, clusters.begin() + 33, 2);
    std::vector<T> data(kCount * kDim);
    for (size_t i = 0; i < kCount; ++i) {
        for (size_t d = 0; d < kDim; ++d) {
            const float center = centroids[(clusters[i] * kDim) + d];
            data[(i * kDim) + d] = static_cast<T>(coordinate(center, whole ? 25 : 2));
        }
    }
    std::vector<float> queries(kQueries * kDim);
    for (size_t q = 0; q < kQueries; ++q) {
        for (size_t d = 0; d < kDim; ++d) {
            const float center = centroids[((q + 1) * kDim) + d];
            queries[(q * kDim) + d] = coordinate(center, whole ? 25 : 2);
        }
    }

    IvfSsdOptions options;
    options.metric = c.metric;
    options.nbits = c.nbits;
    options.routing = c.routing;
    options.mem_dim = c.mem_dim;
    if (c.routing == ivf_ssd::Routing::IRQ) {
        options.num_inner_clusters = 2;
    }
    options.seed = kSeed;
    IvfSsdIndex index(kDim, kClusters, options);
    index.cp().num_threads = 1;
    index.set_centroids(centroids.data(), 1);
    AddOptions add_options;
    add_options.cluster_ids = clusters.data();
    add_options.num_threads = 1;
    index.add(data.data(), kCount, add_options);
    const std::string path = (directory / (std::string(c.name) + ".index")).string();
    index.save(path.c_str(), 1);

    // With every cluster probed and k = kCount, no point is pruned, so the order in which
    // reads complete cannot change the results.
    IvfSsdSearchOptions search;
    search.nprobe = kClusters;
    std::vector<Id> ids(kQueries * kCount);
    std::vector<float> distances(ids.size());
    index.search(queries.data(), kQueries, kCount, ids.data(), distances.data(), search);

    std::ofstream expected(
        directory / (std::string(c.name) + ".expected"), std::ios::binary
    );
    expected.exceptions(std::ios::failbit | std::ios::badbit);
    expected << std::setprecision(std::numeric_limits<float>::max_digits10);
    expected << kCount << ' ' << kDim << ' ' << kQueries << ' ' << kCount << '\n';
    for (size_t i = 0; i < queries.size(); ++i) {
        expected << queries[i] << (i + 1 == queries.size() ? '\n' : ' ');
    }
    for (size_t i = 0; i < ids.size(); ++i) {
        expected << ids[i] << ' ' << distances[i] << '\n';
    }
    expected.close();
}
}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        throw std::invalid_argument("Pass the fixture output directory");
    }
    const std::filesystem::path directory(argv[1]);
    std::filesystem::create_directories(directory);
    using ivf_ssd::Routing;
    write_case<float>(directory, {"ssd2_flat_ip", 2, METRIC_IP, Routing::Flat, 128}, false);
    write_case<float>(directory, {"ssd5_hnsw_ip", 5, METRIC_IP, Routing::HNSW, 64}, false);
    write_case<float>(directory, {"ssd9_irq_l2", 9, METRIC_L2, Routing::IRQ, 64}, false);
    write_case<float>(
        directory, {"ssd32_hnsw_l2", 32, METRIC_L2, Routing::HNSW, 64}, false
    );
    write_case<uint8_t>(
        directory, {"ssd32_uint8_irq_ip", 32, METRIC_IP, Routing::IRQ, 64}, true
    );
    return 0;
}
