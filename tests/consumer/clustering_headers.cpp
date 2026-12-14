// The k-means and e-means headers declare the compiled classes only: they must not
// parse FastScan, rotation, OpenMP, SymphonyQG or visited-set headers.
#include <cstddef>

#include "rabitqlib/clustering/qgemeans.hpp"
#include "rabitqlib/clustering/qgkmeans.hpp"
#include "rabitqlib/clustering/rabitqkmeans.hpp"
#include "rabitqlib/index/training.hpp"

size_t clustering_header_smoke(
    rabitqlib::rabitqkmeans::RaBitQKMeans& flat,
    rabitqlib::qgkmeans::QGKMeans& graph,
    rabitqlib::qgemeans::QGEMeans& mini_batch
) {
    const auto parameters = rabitqlib::default_training_parameters(rabitqlib::METRIC_L2, 1);
    return flat.k + graph.k + mini_batch.k + parameters.niter;
}
