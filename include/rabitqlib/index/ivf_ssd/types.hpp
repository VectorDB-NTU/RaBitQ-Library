#pragma once

#include <cstdint>

namespace rabitqlib::ivf_ssd {
// Centroid routing of IvfSsdIndex. Flat scans all centroids, HNSW searches their graph,
// and IRQ groups them into inner clusters in a two-level IVF-RaBitQ index. All rank by
// L2 distance for METRIC_L2 and cosine similarity for METRIC_IP.
enum class Routing : uint32_t { Flat = 1, HNSW = 3, IRQ = 4 };
}  // namespace rabitqlib::ivf_ssd
