#include "symqg.hpp"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <vector>

#include "../../core/blob.hpp"
#include "../common/cosine.hpp"
#include "../common/parallel_exception.hpp"
#include "../common/search_buffer.hpp"
#include "../common/visited_set.hpp"
#include "rabitqlib/core/data_layout.hpp"
#include "rabitqlib/core/encoder.hpp"
#include "rabitqlib/core/metric.hpp"
#include "rabitqlib/core/pack_excode.hpp"
#include "rabitqlib/core/rotator.hpp"
#include "rabitqlib/fastscan/data_layout.hpp"
#include "rabitqlib/fastscan/detail/estimator_dispatch.hpp"
#include "rabitqlib/fastscan/encoder.hpp"
#include "rabitqlib/fastscan/pack_codes.hpp"
#include "rabitqlib/fastscan/query.hpp"
#include "rabitqlib/index/types.hpp"
#include "rabitqlib/utils/bitops.hpp"
#include "rabitqlib/utils/input_checks.hpp"
#include "rabitqlib/utils/memory.hpp"
#include "rabitqlib/utils/space.hpp"
#include "rabitqlib/utils/tools.hpp"
#include "search_scratch.hpp"

namespace rabitqlib::symqg {

QuantizedQuery::QuantizedQuery(
    const float* rotated_query,
    const float* centroid,
    size_t padded_dim,
    MetricType metric_type
)
    : rotated_query_(rotated_query) {
    g_k1xsumq_ = std::accumulate(rotated_query, rotated_query + padded_dim, 0.0F) / -2;
    g_add_ = metric_type == METRIC_IP ? -dot_product(rotated_query, centroid, padded_dim)
                                      : euclidean_sqr(rotated_query, centroid, padded_dim);
}
QuantizedQuery::QuantizedQuery(const float* rotated_query, const QuantizedQuery& prepared)
    : rotated_query_(rotated_query)
    , g_k1xsumq_(prepared.g_k1xsumq_)
    , g_add_(prepared.g_add_) {}
const float* QuantizedQuery::rotated_query() const { return rotated_query_; }
float QuantizedQuery::g_k1xsumq() const { return g_k1xsumq_; }
float QuantizedQuery::g_add() const { return g_add_; }

size_t QuantizedGraph<float>::checked_add(size_t lhs, size_t rhs) {
    if (lhs > std::numeric_limits<size_t>::max() - rhs) {
        throw std::length_error("QuantizedGraph storage size exceeds size_t");
    }
    return lhs + rhs;
}

size_t QuantizedGraph<float>::checked_multiply(size_t lhs, size_t rhs) {
    if (lhs != 0 && rhs > std::numeric_limits<size_t>::max() / lhs) {
        throw std::length_error("QuantizedGraph storage size exceeds size_t");
    }
    return lhs * rhs;
}

size_t QuantizedGraph<float>::padded_dimension(size_t dim) {
    // Use the same rotated domain as the other indexes.
    return (checked_add(dim, 31) / 32) * 32;
}

size_t QuantizedGraph<float>::num_vertices() const { return max_elements_; }

size_t QuantizedGraph<float>::max_elements() const { return max_elements_; }

size_t QuantizedGraph<float>::num_points() const { return ready_ ? max_elements_ : 0; }

size_t QuantizedGraph<float>::num_stored_points() const {
    return ready_ ? max_elements_ : 0;
}

size_t QuantizedGraph<float>::dimension() const { return dim_; }

size_t QuantizedGraph<float>::degree_bound() const { return max_degree_; }

PID QuantizedGraph<float>::entry_point() const { return entry_point_id_; }

MetricType QuantizedGraph<float>::metric_type() const { return metric_.metric(); }

size_t QuantizedGraph<float>::quantization_bits() const { return quantization_bits_; }

bool QuantizedGraph<float>::is_quantized() const { return quantization_bits_ != 0; }

void QuantizedGraph<float>::rotated_row(PID internal_id, float* out) const {
    if (quantization_bits_ == 0) {
        rotator_->rotate(get_vector(internal_id), out);
    } else {
        reconstruct_quantized_vector(internal_id, out);
    }
}

void QuantizedGraph<float>::begin_build(QGBuildKey /*key*/) { ready_ = false; }

void QuantizedGraph<float>::set_build_vectors(
    QGBuildKey key, const float* centroid, const float* data, size_t num_workers
) {
    begin_build(key);
    set_quantization_centroid(centroid);
    copy_vectors(data, num_workers);
}

void QuantizedGraph<float>::finish_build(
    QGBuildKey /*key*/, PID entry_point, size_t ef_construction, QGInitialization init
) {
    if (entry_point >= max_elements_) {
        throw std::invalid_argument("QuantizedGraph entry point is out of range");
    }
    entry_point_id_ = entry_point;
    ef_construction_ = ef_construction;
    initialization_ = init;
    read_only_ = false;
    ready_ = true;
}

QuantizedGraph<float>::QuantizedGraph() = default;

QuantizedGraph<float>::~QuantizedGraph() = default;

QuantizedGraph<float>::QuantizedGraph(QuantizedGraph<float>&&) noexcept = default;

QuantizedGraph<float>& QuantizedGraph<float>::operator=(QuantizedGraph<float>&&) noexcept =
    default;

QuantizedGraph<float>::QuantizedGraph(
    size_t max_elements,
    size_t dim,
    size_t max_degree,
    MetricType metric_type,
    RotatorType rotator_type,
    size_t quantization_bits,
    uint32_t seed
)
    : max_elements_(max_elements)
    , max_degree_(max_degree)
    , dim_(dim)
    , padded_dim_(dim)
    , metric_(metric_type)
    , quantization_bits_(quantization_bits)
    , seed_(seed)
    , seed_known_(true) {
    validate_configuration(rotator_type);
    padded_dim_ = padded_dimension(dim_);
    initialize(rotator_type, true);
}

void QuantizedGraph<float>::validate_configuration(RotatorType rotator_type) const {
    validate_metric_type(metric_.kernel());
    if (dim_ == 0) {
        throw std::invalid_argument("QuantizedGraph dimension must be positive");
    }
    if (rabitqlib::detail::find_rotator_traits(rotator_type) == nullptr) {
        throw std::invalid_argument("QuantizedGraph rotator type is invalid");
    }
    if (max_degree_ == 0 || max_degree_ % fastscan::kBatchSize != 0) {
        throw std::invalid_argument(
            "QuantizedGraph degree bound must be a positive multiple of 32"
        );
    }
    if (max_degree_ >= max_elements_) {
        throw std::invalid_argument(
            "QuantizedGraph degree bound must be smaller than the number of points"
        );
    }
    if (max_elements_ > buffer::kSearchBufferMaxPointCount) {
        throw std::invalid_argument(
            "QuantizedGraph point count exceeds the search-buffer ID limit"
        );
    }
    if (entry_point_id_ >= max_elements_) {
        throw std::invalid_argument("QuantizedGraph entry point is out of range");
    }
    if (quantization_bits_ != 0 && quantization_bits_ != 4 && quantization_bits_ != 8) {
        throw std::invalid_argument(
            "QuantizedGraph quantization bits must be 0 (vanilla), 4, or 8"
        );
    }
}

void QuantizedGraph<float>::copy_vectors(const float* data, size_t num_workers) {
    const int omp_num_threads = static_cast<int>(num_workers);
    if (quantization_bits_ != 0) {
        if (centroid_.size() != padded_dim_) {
            throw std::logic_error(
                "QuantizedGraph quantization centroid must be set before copying vectors"
            );
        }
        index_detail::ParallelException failure;
#pragma omp parallel num_threads(omp_num_threads)
        {
            std::vector<float> rotated_data;
            std::vector<uint8_t> quantized_data;
            try {
                rotated_data.resize(padded_dim_);
                quantized_data.resize(padded_dim_);
            } catch (...) { failure.capture(); }
#pragma omp for schedule(static)
            for (std::ptrdiff_t index = 0;
                 index < static_cast<std::ptrdiff_t>(max_elements_);
                 ++index) {
                if (failure.failed()) {
                    continue;
                }
                try {
                    const size_t i = static_cast<size_t>(index);
                    rotator_->rotate(data + (dim_ * i), rotated_data.data());
                    ExDataMap<float> output(
                        get_quantized_vector(static_cast<PID>(i)),
                        padded_dim_,
                        quantization_bits_
                    );
                    float f_add;
                    float f_rescale;
                    float unused_f_error = 0;
                    quant::quantize_full_single(
                        rotated_data.data(),
                        centroid_.data(),
                        padded_dim_,
                        quantization_bits_,
                        quantized_data.data(),
                        f_add,
                        f_rescale,
                        unused_f_error,
                        metric_.kernel()
                    );
                    output.f_add_ex() = f_add;
                    output.f_rescale_ex() = f_rescale;
                    quant::rabitq_impl::ex_bits::packing_rabitqplus_code(
                        quantized_data.data(),
                        output.ex_code(),
                        padded_dim_,
                        quantization_bits_
                    );
                } catch (...) { failure.capture(); }
            }
        }
        failure.rethrow();
        return;
    }
#pragma omp parallel for schedule(static) num_threads(omp_num_threads)
    for (std::ptrdiff_t index = 0; index < static_cast<std::ptrdiff_t>(max_elements_);
         ++index) {
        const size_t i = static_cast<size_t>(index);
        const float* src = data + (dim_ * i);
        float* dst = get_vector(static_cast<PID>(i));
        std::copy(src, src + dim_, dst);
    }
}

void QuantizedGraph<float>::set_quantization_centroid(const float* centroid) {
    if (quantization_bits_ == 0) {
        return;
    }
    centroid_.resize(padded_dim_);
    rotator_->rotate(centroid, centroid_.data());
}

std::optional<uint32_t> QuantizedGraph<float>::seed() const {
    return seed_known_ ? std::optional<uint32_t>(seed_) : std::nullopt;
}

std::optional<size_t> QuantizedGraph<float>::ef_construction() const {
    return ef_construction_ != 0 ? std::optional<size_t>(ef_construction_) : std::nullopt;
}

std::optional<QGInitialization> QuantizedGraph<float>::initialization() const {
    return initialization_;
}

void QuantizedGraph<float>::search_impl(
    const float* query, uint32_t k, uint32_t* result_ids, float* distances, size_t ef_search
) const {
    check_coordinates(query, dim_, dim_, "QuantizedGraph search query");
    // Pools never need more slots than points; search pads the rest of k.
    detail::SearchScratch scratch(
        padded_dim_,
        max_degree_,
        std::min(ef_search, max_elements_),
        std::min<size_t>(k, max_elements_)
    );
    thread_local VisitedSet visited;
    thread_local size_t visited_size = 0;
    if (visited_size != max_elements_) {
        visited.initialize(max_elements_, max_elements_ / 10);
        visited_size = max_elements_;
    }
    search_with_scratch_impl(
        query, k, result_ids, distances, scratch.view(visited), kPidMax, nullptr
    );
}

void QuantizedGraph<float>::search_batch_with_ef(
    const float* queries,
    size_t num_queries,
    uint32_t k,
    uint32_t* result_ids,
    float* distances,
    size_t ef_search,
    size_t num_threads
) const {
    if (num_queries == 0) {
        return;
    }
    validate_search(queries, k, result_ids, distances, ef_search);
    const size_t max_values = std::numeric_limits<size_t>::max() / sizeof(float);
    if (num_queries > max_values / dim_ || num_queries > max_values / k) {
        throw std::length_error("QuantizedGraph query batch is too large");
    }
    if (num_queries == 1) {
        search_impl(queries, k, result_ids, distances, ef_search);
        return;
    }
    check_coordinates(queries, num_queries * dim_, dim_, "QuantizedGraph search queries");

    const int num_workers = rabitqlib::detail::openmp_team_size(num_threads, num_queries);
    index_detail::ParallelException failure;
#pragma omp parallel num_threads(num_workers) if (num_workers > 1)
    {
        // Allocate and release scratch on its worker, retaining it across queries.
        std::optional<detail::SearchScratch> scratch;
        VisitedSet visited;
        try {
            scratch.emplace(
                padded_dim_,
                max_degree_,
                std::min(ef_search, max_elements_),
                std::min<size_t>(k, max_elements_)
            );
            visited.initialize(max_elements_, max_elements_ / 10);
        } catch (...) { failure.capture(); }
#pragma omp for schedule(dynamic)
        for (std::ptrdiff_t query_index = 0;
             query_index < static_cast<std::ptrdiff_t>(num_queries);
             ++query_index) {
            if (failure.failed()) {
                continue;
            }
            const size_t i = static_cast<size_t>(query_index);
            try {
                auto& local = *scratch;
                search_with_scratch_impl(
                    queries + i * dim_,
                    k,
                    result_ids + i * k,
                    distances + i * k,
                    local.view(visited),
                    kPidMax,
                    nullptr
                );
            } catch (...) { failure.capture(); }
        }
    }
    failure.rethrow();
}

void QuantizedGraph<float>::validate_search(
    const float* query,
    uint32_t k,
    const uint32_t* result_ids,
    const float* distances,
    size_t ef_search
) const {
    if (!ready_ || rotator_ == nullptr) {
        throw std::logic_error("QuantizedGraph must be built or loaded before search");
    }
    if (query == nullptr || result_ids == nullptr || distances == nullptr) {
        throw std::invalid_argument("QuantizedGraph search buffers must not be null");
    }
    // Fewer than k results are padded, so k may exceed the point count.
    if (k == 0 || k > buffer::kSearchBufferMaxPointCount) {
        throw std::invalid_argument("QuantizedGraph k must be between 1 and 2^31");
    }
    if (ef_search < k) {
        throw std::invalid_argument("QuantizedGraph ef must be at least k");
    }
}

float QuantizedGraph<float>::point_distance(
    const float* raw_query, const QuantizedQuery* quantized_query, PID internal_id
) const {
    if (quantized_query != nullptr) {
        return quantized_distance(*quantized_query, internal_id);
    }
    return raw_dist_func_(raw_query, get_vector(internal_id), dim_);
}

// Scan a data row and store estimated neighbor distances. The caller scores the current
// vertex from either its raw vector (vanilla QG) or its 4/8-bit code (qg-quant).
void QuantizedGraph<float>::scan_neighbors(
    const BatchQuery<float>& query_wrapper,
    PID internal_id,
    float* estimated_distances,
    buffer::SearchBuffer<float>& search_pool,
    VisitedSet& visited,
    size_t num_neighbors
) const {
    const auto* batch_data = get_batch_data(internal_id);
    const auto neighbors = get_neighbors(internal_id);
    for (size_t begin = 0; begin < num_neighbors; begin += fastscan::kBatchSize) {
        const float threshold = search_pool.top_dist();
        uint32_t candidate_mask = simd::qg_batch_estdist_mask(
            batch_data, query_wrapper, padded_dim_, estimated_distances + begin, threshold
        );
        batch_data += QGBatchDataMap<float>::data_bytes(padded_dim_);

        // Construction can leave a partial batch with stale IDs in its unused lanes.
        const size_t remaining = num_neighbors - begin;
        if (remaining < fastscan::kBatchSize) {
            candidate_mask &= (uint32_t{1} << remaining) - 1;
        }

        while (candidate_mask != 0) {
            const auto lane = static_cast<size_t>(bitops::countr_zero32(candidate_mask));
            candidate_mask &= candidate_mask - 1;
            const size_t i = begin + lane;
            PID neighbor_id = neighbors[i];
            float dist = estimated_distances[i];

            if (search_pool.is_full(dist) || visited.get(neighbor_id)) {
                continue;
            }
            search_pool.insert(neighbor_id, dist);  // update search buffer
            memory::mem_prefetch_l2(get_row_data(search_pool.next_id()), 10);
        }
    }
}

void QuantizedGraph<float>::update_results(
    buffer::SearchBuffer<float>& result_pool,
    VisitedSet& visited,
    const float* query,
    const QuantizedQuery* quantized_query
) const {
    if (result_pool.is_full()) {
        return;
    }

    const auto& pool_data = result_pool.data();
    const std::vector<AnnCandidate<float>> data(
        pool_data.begin(),
        pool_data.begin() + static_cast<std::ptrdiff_t>(result_pool.size())
    );
    for (const auto& record : data) {
        auto neighbors = get_neighbors(record.id);
        for (size_t i = 0; i < max_degree_; ++i) {
            PID neighbor_id = neighbors[i];
            if (!visited.test_and_set(neighbor_id)) {
                result_pool.insert(
                    neighbor_id, point_distance(query, quantized_query, neighbor_id)
                );
            }
        }
        if (result_pool.is_full()) {
            break;
        }
    }
}

void QuantizedGraph<float>::initialize_layout() {
    if (quantization_bits_ == 0) {
        batch_data_offset_ = checked_multiply(dim_, sizeof(float));
    } else {
        batch_data_offset_ = ExDataMap<float>::data_bytes(padded_dim_, quantization_bits_);
    }

    const size_t batch_bytes = QGBatchDataMap<float>::data_bytes(padded_dim_);
    neighbor_offset_ = checked_add(
        batch_data_offset_,
        checked_multiply(batch_bytes, max_degree_ / fastscan::kBatchSize)
    );
    record_bytes_ =
        checked_add(neighbor_offset_, checked_multiply(max_degree_, sizeof(PID)));
}

void QuantizedGraph<float>::initialize(RotatorType rotator_type, bool randomize_rotation) {
    if (randomize_rotation) {
        rotator_.reset(choose_rotator<float>(dim_, rotator_type, padded_dim_, seed_));
    } else {
        rotator_ = rotator_impl::make_rotator_for_loading(dim_, rotator_type, padded_dim_);
    }

    assert(padded_dim_ % 32 == 0);
    assert(padded_dim_ >= dim_);

    initialize_layout();

    const size_t data_bytes = checked_multiply(max_elements_, record_bytes_);
    assert(record_bytes_ % sizeof(float) == 0);
    data_ = RowStorage(data_bytes / sizeof(float));

    raw_dist_func_ =
        metric_.kernel() == METRIC_IP ? dot_product_dis<float> : euclidean_sqr<float>;
    if (quantization_bits_ != 0) {
        quantized_ip_func_ = select_excode_ipfunc(quantization_bits_);
    }
}

float QuantizedGraph<float>::quantized_distance(
    const QuantizedQuery& query, PID internal_id
) const {
    ConstExDataMap<float> data(
        get_quantized_vector(internal_id), padded_dim_, quantization_bits_
    );
    return quant::full_est_dist(
        data.ex_code(),
        query.rotated_query(),
        quantized_ip_func_,
        padded_dim_,
        quantization_bits_,
        data.f_add_ex(),
        data.f_rescale_ex(),
        query.g_add(),
        query.g_k1xsumq()
    );
}

void QuantizedGraph<float>::reconstruct_quantized_vector(
    PID internal_id, float* reconstructed
) const {
    ConstExDataMap<float> data(
        get_quantized_vector(internal_id), padded_dim_, quantization_bits_
    );
    std::vector<uint8_t> quantized_data(padded_dim_);
    quant::rabitq_impl::ex_bits::unpacking_rabitqplus_code(
        data.ex_code(), quantized_data.data(), padded_dim_, quantization_bits_
    );
    quant::reconstruct_full_vec(
        quantized_data.data(),
        centroid_.data(),
        padded_dim_,
        quantization_bits_,
        data.f_rescale_ex(),
        reconstructed,
        metric_.kernel()
    );
}

// Encode a logical neighbor-ID row, including physical storage for tail batches.
void QuantizedGraph<float>::encode_neighbors(
    QGBuildKey /*key*/,
    PID internal_id,
    const std::vector<PID>& new_neighbors,
    const float* rotated_data,
    const float* rotated_source
) {
    size_t num_neighbors = new_neighbors.size();

    if (num_neighbors == 0) {
        return;
    }
    auto neighbor_ptr = get_neighbors(internal_id);
    for (size_t i = 0; i < num_neighbors; ++i) {
        neighbor_ptr[i] = new_neighbors[i];
    }

    // Quantize neighbor batches against the source vertex.
    auto* batch_data = get_batch_data(internal_id);
    for (size_t i = 0; i < num_neighbors; i += fastscan::kBatchSize) {
        const size_t batch_size = std::min(num_neighbors - i, fastscan::kBatchSize);
        quant::quantize_qg_batch(
            rotated_data + (i * padded_dim_),
            rotated_source,
            batch_size,
            padded_dim_,
            batch_data,
            metric_.kernel()
        );
        if (batch_size < fastscan::kBatchSize) {
            QGBatchDataMap<float> batch(batch_data, padded_dim_);
            std::fill(
                batch.f_add() + static_cast<std::ptrdiff_t>(batch_size),
                batch.f_add() + fastscan::kBatchSize,
                0.0F
            );
            std::fill(
                batch.f_rescale() + static_cast<std::ptrdiff_t>(batch_size),
                batch.f_rescale() + fastscan::kBatchSize,
                0.0F
            );
        }

        batch_data += QGBatchDataMap<float>::data_bytes(padded_dim_);
    }
}

void QuantizedGraph<float>::search_with_scratch(
    const float* __restrict__ query,
    uint32_t k,
    uint32_t* __restrict__ result_ids,
    float* __restrict__ distances,
    float* __restrict__ rotated_query,
    float* __restrict__ estimated_distances,
    float* __restrict__ lookup_table,
    BatchQuery<float>& batch_query,
    buffer::SearchBuffer<float>& search_pool,
    buffer::SearchBuffer<float>& result_pool,
    VisitedSet& visited,
    PID hint,
    const float* g_k1xsumq
) const {
    // The search pool's capacity is this call's ef_search.
    validate_search(query, k, result_ids, distances, search_pool.capacity());
    if (result_pool.capacity() != k) {
        throw std::invalid_argument("QuantizedGraph result pool capacity must equal k");
    }
    check_coordinates(query, dim_, dim_, "QuantizedGraph search query");
    search_with_scratch_impl(
        query,
        k,
        result_ids,
        distances,
        {rotated_query,
         estimated_distances,
         lookup_table,
         batch_query,
         search_pool,
         result_pool,
         visited},
        hint,
        g_k1xsumq
    );
}

void detail::search_with_workspace(
    const QuantizedGraph<float>& graph,
    const float* query,
    uint32_t k,
    uint32_t* result_ids,
    float* distances,
    detail::SearchScratchView scratch,
    PID hint,
    const float* g_k1xsumq
) {
    graph.search_with_scratch(
        query,
        k,
        result_ids,
        distances,
        scratch.rotated_query,
        scratch.estimated_distances,
        scratch.lookup_table,
        scratch.batch_query,
        scratch.search_pool,
        scratch.result_pool,
        scratch.visited,
        hint,
        g_k1xsumq
    );
}

void QuantizedGraph<float>::search_with_scratch_impl(
    const float* __restrict__ query,
    uint32_t k,
    uint32_t* __restrict__ result_ids,
    float* __restrict__ distances,
    detail::SearchScratchView scratch,
    PID hint,
    const float* g_k1xsumq
) const {
    if (scratch.rotated_query == nullptr || scratch.estimated_distances == nullptr ||
        scratch.lookup_table == nullptr) {
        throw std::invalid_argument("QuantizedGraph search buffers must not be null");
    }
    if (hint != kPidMax && hint >= max_elements_) {
        throw std::invalid_argument("QuantizedGraph search hint is outside the graph");
    }
    if (!scratch.visited.initialized()) {
        throw std::invalid_argument("QuantizedGraph visited set must be initialized");
    }

    if (metric_.cosine()) {
        // Every search path ends here; the buffer is reused across this thread's queries.
        thread_local std::vector<float> normalized_query;
        normalized_query.resize(dim_);
        index_detail::normalize_vector(query, normalized_query.data(), dim_);
        query = normalized_query.data();
    }
    rotator_->rotate(query, scratch.rotated_query);
    std::optional<QuantizedQuery> quantized_query;
    if (quantization_bits_ != 0) {
        quantized_query.emplace(
            scratch.rotated_query, centroid_.data(), padded_dim_, metric_.kernel()
        );
    }
    const auto* quantized = quantized_query ? &*quantized_query : nullptr;
    scratch.batch_query.reset(
        scratch.rotated_query,
        padded_dim_,
        scratch.lookup_table,
        metric_.kernel(),
        g_k1xsumq
    );
    scratch.search_pool.clear();
    scratch.result_pool.clear();
    scratch.visited.clear();

    if (hint != kPidMax && hint != entry_point_id_) {
        scratch.search_pool.insert(hint, point_distance(query, quantized, hint));
    }
    scratch.search_pool.insert(entry_point_id_, std::numeric_limits<float>::max());

    while (scratch.search_pool.has_next()) {
        const PID current = scratch.search_pool.pop();
        if (scratch.visited.test_and_set(current)) {
            continue;
        }

        const float vertex_distance = point_distance(query, quantized, current);
        scratch.batch_query.set_g_add(vertex_distance);
        scan_neighbors(
            scratch.batch_query,
            current,
            scratch.estimated_distances,
            scratch.search_pool,
            scratch.visited,
            max_degree_
        );
        scratch.result_pool.insert(current, vertex_distance);
    }

    update_results(scratch.result_pool, scratch.visited, query, quantized);
    // Pad when the graph reaches fewer than k points. The pool holds at most k.
    const size_t found = scratch.result_pool.size();
    scratch.result_pool.copy_results(result_ids, distances);
    std::fill(result_ids + found, result_ids + k, kPidMax);
    std::fill(distances + found, distances + k, std::numeric_limits<float>::infinity());
}

}  // namespace rabitqlib::symqg
