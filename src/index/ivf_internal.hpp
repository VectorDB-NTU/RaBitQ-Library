#pragma once

#include <cstddef>
#include <limits>

#include "rabitqlib/core/data_layout.hpp"
#include "rabitqlib/fastscan/data_layout.hpp"
#include "rabitqlib/index/ivf/ivf.hpp"

namespace rabitqlib::ivf {

// remove() marks a point by this f_add; save and load keep the marker.
inline constexpr float kRemovedFAdd = std::numeric_limits<float>::infinity();

// Keep the original inlining intent inside the IVF translation units, especially the
// per-vector stride calculation. Public consumers only need the declarations.
inline size_t IVF::batch_bytes() const {
    return BatchDataMap<float>::data_bytes(padded_dim_);
}

inline size_t IVF::rerank_vector_bytes() const {
    return raw_reranking_ ? sizeof(float) * dim_
                          : ExDataMap<float>::data_bytes(padded_dim_, ex_bits_);
}

inline size_t IVF::rerank_data_bytes(size_t cluster_size) const {
    return rerank_vector_bytes() * cluster_size;
}

}  // namespace rabitqlib::ivf
