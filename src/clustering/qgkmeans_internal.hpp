#pragma once

#include "rabitqlib/clustering/detail/qg_assigner.hpp"
#include "rabitqlib/clustering/qgkmeans.hpp"

namespace rabitqlib::qgkmeans::detail {

[[nodiscard]] clustering::detail::QGGraphSettings graph_settings(
    const QGKMeansParameters& cp
);

// Whether training searches the same vectors more than once.
[[nodiscard]] bool reuses_query_sums(const QGKMeansParameters& cp);

}  // namespace rabitqlib::qgkmeans::detail
