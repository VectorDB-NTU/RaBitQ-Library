#pragma once

#include <cstddef>
#include <vector>

#include "rabitqlib/clustering/detail/kmeans.hpp"  // IWYU pragma: export
#include "rabitqlib/clustering/parameters.hpp"     // IWYU pragma: export

namespace rabitqlib::rabitqkmeans {

namespace detail {

// LloydKMeans policy of RaBitQKMeans: training encodes the points once and scans
// them with one FastScan query per moving centroid. The Worker is compiled in
// src/clustering.
struct RaBitQAssignment {
    static constexpr const char* kName = "RaBitQKMeans";

    // Kept by the model after training: later assignments encode points around
    // the training center, independently of the other points in a call.
    struct ModelState {
        std::vector<float> center;
    };

    class Worker;
};

}  // namespace detail

}  // namespace rabitqlib::rabitqkmeans

namespace rabitqlib::clustering::detail {
extern template class LloydKMeans<
    rabitqkmeans::RaBitQKMeansParameters,
    rabitqkmeans::detail::RaBitQAssignment>;
}  // namespace rabitqlib::clustering::detail

namespace rabitqlib::rabitqkmeans {

/** K-means with a graph-free RaBitQ scan, recommended for small cluster counts. */
class RaBitQKMeans : public clustering::detail::
                         LloydKMeans<RaBitQKMeansParameters, detail::RaBitQAssignment> {
    using Base =
        clustering::detail::LloydKMeans<RaBitQKMeansParameters, detail::RaBitQAssignment>;

   public:
    RaBitQKMeans(size_t d, size_t k);
    RaBitQKMeans(size_t d, size_t k, const RaBitQKMeansParameters& cp);
    RaBitQKMeans(const RaBitQKMeans& other);
    RaBitQKMeans(RaBitQKMeans&& other) noexcept;
    RaBitQKMeans& operator=(const RaBitQKMeans& other);
    RaBitQKMeans& operator=(RaBitQKMeans&& other) noexcept;
    ~RaBitQKMeans();
};

}  // namespace rabitqlib::rabitqkmeans
