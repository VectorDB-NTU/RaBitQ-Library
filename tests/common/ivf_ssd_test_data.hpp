#ifndef RABITQ_TEST_IVF_SSD_TEST_DATA_HPP
#define RABITQ_TEST_IVF_SSD_TEST_DATA_HPP

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <random>
#include <string>
#include <system_error>
#include <vector>

#include "rabitqlib/core/metric.hpp"
#include "rabitqlib/index/ivf_ssd/types.hpp"
#include "temp_file.hpp"

namespace rabitq_test {

// Owns the scratch directory and removes its contents on destruction.
class ScratchParent {
   public:
    explicit ScratchParent(const std::string& name)
        : path_(::testing::TempDir() + process_unique(name)) {
        std::error_code ignored;
        std::filesystem::remove_all(path_, ignored);
        std::filesystem::create_directories(path_);
    }
    ~ScratchParent() {
        std::error_code ignored;
        std::filesystem::remove_all(path_, ignored);
    }
    ScratchParent(const ScratchParent&) = delete;
    ScratchParent& operator=(const ScratchParent&) = delete;

    [[nodiscard]] const std::string& path() const { return path_; }
    [[nodiscard]] size_t num_entries() const {
        return static_cast<size_t>(std::distance(
            std::filesystem::directory_iterator(path_),
            std::filesystem::directory_iterator()
        ));
    }

   private:
    std::string path_;
};

inline std::vector<std::string> directory_entries(const std::string& path) {
    std::vector<std::string> names;
    for (const auto& entry : std::filesystem::directory_iterator(path)) {
        names.push_back(entry.path().filename().string());
    }
    std::sort(names.begin(), names.end());
    return names;
}

inline std::vector<char> file_bytes(const std::string& path) {
    std::ifstream input(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
}

inline bool same_files(const std::string& first, const std::string& second) {
    return file_bytes(first) == file_bytes(second) &&
           file_bytes(first + ".ssd") == file_bytes(second + ".ssd");
}

// Point i belongs to cluster i % num_clusters.
inline std::vector<float> clustered(
    size_t num_points, size_t dim, size_t num_clusters, uint32_t seed
) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> normal;
    std::vector<float> offsets(num_clusters * dim);
    for (float& value : offsets) {
        value = 2.0F * normal(rng);
    }
    std::vector<float> data(num_points * dim);
    for (size_t i = 0; i < num_points; ++i) {
        for (size_t d = 0; d < dim; ++d) {
            data[(i * dim) + d] = offsets[((i % num_clusters) * dim) + d] + normal(rng);
        }
    }
    return data;
}

inline std::vector<float> cluster_means(
    const std::vector<float>& data, size_t dim, size_t num_clusters
) {
    const size_t num_points = data.size() / dim;
    std::vector<double> sums(num_clusters * dim, 0.0);
    std::vector<size_t> counts(num_clusters, 0);
    for (size_t i = 0; i < num_points; ++i) {
        ++counts[i % num_clusters];
        for (size_t d = 0; d < dim; ++d) {
            sums[((i % num_clusters) * dim) + d] += data[(i * dim) + d];
        }
    }
    std::vector<float> means(sums.size());
    for (size_t i = 0; i < means.size(); ++i) {
        means[i] = static_cast<float>(sums[i] / static_cast<double>(counts[i / dim]));
    }
    return means;
}

// Find the minimum budget to within 1 KiB. Assume fits is monotonic.
template <typename Fits>
size_t smallest_fitting_budget(const Fits& fits) {
    size_t low = 0;
    size_t high = size_t{1} << 20;
    while (high < (size_t{1} << 40) && !fits(high)) {
        low = high;
        high *= 2;
    }
    while (high - low > 1024) {
        const size_t budget = low + ((high - low) / 2);
        (fits(budget) ? high : low) = budget;
    }
    return high;
}

inline double dot(const float* a, const float* b, size_t dim) {
    double sum = 0;
    for (size_t i = 0; i < dim; ++i) {
        sum += static_cast<double>(a[i]) * b[i];
    }
    return sum;
}

inline double distance_sqr(const float* a, const float* b, size_t dim) {
    double sum = 0;
    for (size_t i = 0; i < dim; ++i) {
        const double difference = static_cast<double>(a[i]) - b[i];
        sum += difference * difference;
    }
    return sum;
}

inline const char* metric_name(rabitqlib::MetricType metric) {
    return metric == rabitqlib::METRIC_L2 ? "L2" : "IP";
}

inline const char* routing_name(rabitqlib::ivf_ssd::Routing routing) {
    switch (routing) {
        case rabitqlib::ivf_ssd::Routing::Flat:
            return "Flat";
        case rabitqlib::ivf_ssd::Routing::HNSW:
            return "HNSW";
        case rabitqlib::ivf_ssd::Routing::IRQ:
            return "IRQ";
    }
    return "unknown";
}

}  // namespace rabitq_test

#endif  // RABITQ_TEST_IVF_SSD_TEST_DATA_HPP
