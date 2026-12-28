#include "hnsw.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <queue>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "../common/cosine.hpp"
#include "../common/parallel_for.hpp"
#include "../common/search_buffer.hpp"
#include "../common/visited_pool.hpp"
#include "hnsw_dispatch.hpp"
#include "hnsw_quant.hpp"
#include "hnsw_search_layers.hpp"
#include "rabitqlib/clustering/rabitqkmeans.hpp"
#include "rabitqlib/core/data_layout.hpp"
#include "rabitqlib/core/encoder.hpp"
#include "rabitqlib/core/estimator.hpp"
#include "rabitqlib/core/metric.hpp"
#include "rabitqlib/core/pack_excode.hpp"
#include "rabitqlib/core/query.hpp"
#include "rabitqlib/core/rotator.hpp"
#include "rabitqlib/index/types.hpp"
#include "rabitqlib/utils/input_checks.hpp"
#include "rabitqlib/utils/memory.hpp"
#include "rabitqlib/utils/space.hpp"
#include "rabitqlib/utils/tools.hpp"

namespace rabitqlib::hnsw {

namespace {
// Seed of the levels of new points in an index loaded from a file that does not record
// its seed (releases up to 0.8); seed() still returns no value.
constexpr uint64_t kSeedlessLevelSeed = 100;
// -log(u) with u in (0, 1] stays below 37, so levels from 1/ln(M) with M >= 2 stay
// below 54; the bound only keeps a crafted multiplier from overflowing the conversion.
constexpr double kMaxLevel = 64.0;

// The level of a new point, a pure function of the seed and the point's label, so that
// levels do not depend on the thread schedule, on save and load, or on failed attempts.
// u is output label + 1 of SplitMix64 seeded with seed, mapped to (0, 1].
int point_level(uint64_t seed, double multiplier, PID label) {
    uint64_t z = seed + ((uint64_t{label} + 1) * 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z ^= z >> 31;
    const double u = static_cast<double>((z >> 11) + 1) * 0x1.0p-53;
    return static_cast<int>(std::min(-std::log(u) * multiplier, kMaxLevel));
}
}  // namespace

HierarchicalNSW::HierarchicalNSW() = default;
HierarchicalNSW::~HierarchicalNSW() = default;
// Every member must be nothrow move-assignable: a throwing move would terminate.
HierarchicalNSW& HierarchicalNSW::operator=(HierarchicalNSW&& other) noexcept = default;
void HierarchicalNSW::AlignedDeleter::operator()(char* pointer) const noexcept {
    memory::aligned_deallocate(pointer);
}
void HierarchicalNSW::LinkDeleter::operator()(char* pointer) const noexcept {
    std::free(pointer);
}

HierarchicalNSW::HierarchicalNSW(
    size_t max_elements,
    size_t dim,
    size_t total_bits,
    size_t M,
    size_t ef_construction,
    size_t random_seed,
    MetricType metric_type
)
    : metric_(metric_type)
    , link_list_locks_(max_elements)
    , element_levels_(max_elements)
    , raw_dist_func_(
          (metric_.kernel() == METRIC_IP) ? dot_product_dis<float> : euclidean_sqr<float>
      ) {
    static_assert(
        buffer::kSearchBufferMaxPointCount <= kRemovedMask,
        "cluster IDs must leave the removal bit free"
    );
    validate_metric_type(metric_.kernel());
    if (M < 2) {
        throw std::invalid_argument("HNSW M must be at least 2");
    }
    if (max_elements == 0) {
        throw std::invalid_argument("HNSW max_elements must be greater than zero");
    }
    max_elements_ = max_elements;
    dim_ = dim;
    rotator_.reset(
        choose_rotator<float>(
            dim,
            RotatorType::FhtBlockRotator,
            round_up_to_multiple(dim_, 32),
            static_cast<uint32_t>(random_seed)
        )
    );
    padded_dim_ = rotator_->size();
    assert(padded_dim_ % 32 == 0);
    assert(padded_dim_ >= dim_);
    ex_bits_ = total_bits - 1;

    if (total_bits < 1 || total_bits > 9) {
        throw std::invalid_argument("HNSW quantization bits must be in [1, 9]");
    }

    ip_func_ = select_excode_ipfunc(ex_bits_);

    M_ = std::min(M, kMaxM);

    upper_layer_max_degree_ = M_;
    base_layer_max_degree_ = M_ * 2;
    ef_construction_ = std::max(ef_construction, M_);

    set_record_layout();
    data_level0_memory_.reset(
        memory::huge_page_allocate<char>(max_elements_ * level0_record_bytes_)
    );

    seed_ = random_seed;

    visited_set_pool_ = std::make_unique<VisitedSetPool>(1, max_elements_);

    link_lists_.reserve(max_elements_);
    level_multiplier_ = 1 / std::log(1.0 * static_cast<double>(M_));

    query_config_ = quant::faster_config(padded_dim_, SplitSingleQuery<float>::kNumBits);
}

void HierarchicalNSW::set_record_layout() {
    bin_data_bytes_ = BinDataMap<float>::data_bytes(padded_dim_);
    ex_data_bytes_ = ExDataMap<float>::data_bytes(padded_dim_, ex_bits_);
    // Level 0: link count and links, cluster ID, external label, then the codes.
    level0_links_bytes_ = (base_layer_max_degree_ + 1) * sizeof(PID);
    label_offset_ = level0_links_bytes_ + sizeof(PID);
    bin_data_offset_ = label_offset_ + sizeof(PID);
    ex_data_offset_ = bin_data_offset_ + bin_data_bytes_;
    level0_record_bytes_ = ex_data_offset_ + ex_data_bytes_;
    upper_layer_links_bytes_ = (upper_layer_max_degree_ + 1) * sizeof(PID);
}

void HierarchicalNSW::check_writable(const char* operation) const {
    if (read_only_) {
        throw std::logic_error(
            std::string(
                "HNSW index was loaded from a file with features this release "
                "cannot update, so it cannot "
            ) +
            operation
        );
    }
}

void HierarchicalNSW::construct(
    size_t num_clusters,
    const float* centroids,
    size_t num_points,
    const float* data,
    PID* cluster_ids,
    size_t num_threads,
    bool fast_quantization
) {
    if (num_clusters_ != 0 || num_stored_points_ != 0) {
        throw std::logic_error("HNSW index is already trained, constructed or loaded");
    }
    if (num_clusters == 0 || num_clusters > buffer::kSearchBufferMaxPointCount) {
        throw std::invalid_argument("HNSW cluster count is out of range");
    }
    if (num_points == 0 || num_points > max_elements_ ||
        num_points > buffer::kSearchBufferMaxPointCount) {
        throw std::invalid_argument("HNSW point count is out of range");
    }
    if (centroids == nullptr || data == nullptr || cluster_ids == nullptr) {
        throw std::invalid_argument("HNSW construction inputs must not be null");
    }
    if (num_clusters > std::numeric_limits<size_t>::max() / sizeof(float) / padded_dim_) {
        throw std::invalid_argument("HNSW centroids exceed addressable storage");
    }
    for (size_t i = 0; i < num_points; ++i) {
        if (cluster_ids[i] >= num_clusters) {
            throw std::invalid_argument("HNSW cluster ID is out of range");
        }
    }
    check_coordinates(data, num_points * dim_, dim_, "HNSW construction data");
    check_coordinates(centroids, num_clusters * dim_, dim_, "HNSW construction centroids");
    std::vector<float> normalized;
    std::vector<float> scaled_centroids;
    if (metric_.cosine()) {
        normalized = index_detail::normalized_rows(data, num_points, dim_, num_threads);
        data = normalized.data();
        scaled_centroids =
            index_detail::normalized_rows(centroids, num_clusters, dim_, num_threads);
        centroids = scaled_centroids.data();
    }

    try {
        num_clusters_ = num_clusters;
        const size_t centroids_bytes = num_clusters_ * padded_dim_ * sizeof(float);
        centroids_memory_.reset(memory::huge_page_allocate<char>(centroids_bytes));

        for (size_t i = 0; i < num_clusters; ++i) {
            rotator_->rotate(
                centroids + (i * dim_),
                reinterpret_cast<float*>(centroids_memory_.get()) + (i * padded_dim_)
            );
        }

        link_exact(num_points, data, cluster_ids, num_threads, fast_quantization);
    } catch (...) {
        // Also discard the centroids, retaining capacity and rotation for a retry.
        centroids_memory_.reset();
        num_clusters_ = 0;
        throw;
    }
}

void HierarchicalNSW::link_exact(
    size_t num_points,
    const float* data,
    const PID* cluster_ids,
    size_t num_threads,
    bool fast_quantization
) {
    try {
        quant::RabitqConfig config;
        if (fast_quantization) {
            config = quant::faster_config(padded_dim_, ex_bits_ + 1);
        }

        construction_data_ = data;
        link_lists_.resize(num_points);
        num_stored_points_ = num_points;
        index_detail::parallel_for(
            0, num_points, num_threads, [&](size_t index, size_t /*thread*/) {
                add_point(index, cluster_ids[index], config);
            }
        );
    } catch (...) {
        // parallel_for joins every worker before propagating an exception.
        // Discard the partial graph, retaining capacity, rotation and centroids.
        std::fill_n(element_levels_.begin(), num_points, 0);
        link_lists_.clear();
        num_stored_points_ = 0;
        num_removed_ = 0;
        entry_point_id_ = kPidMax;
        max_level_ = -1;
        construction_data_ = nullptr;
        throw;
    }
    construction_data_ = nullptr;
}

void HierarchicalNSW::set_centroids(size_t num_clusters, const float* centroids) {
    set_centroids_impl(num_clusters, centroids, /*given=*/true);
}

void HierarchicalNSW::set_centroids_impl(
    size_t num_clusters, const float* centroids, bool given
) {
    if (level0_record_bytes_ == 0) {
        throw std::logic_error("HNSW index must be initialized before setting centroids");
    }
    if (num_stored_points_ != 0) {
        throw std::logic_error("HNSW cannot replace the centroids of an index with points");
    }
    if (num_clusters == 0 || num_clusters > buffer::kSearchBufferMaxPointCount) {
        throw std::invalid_argument("HNSW cluster count is out of range");
    }
    if (centroids == nullptr) {
        throw std::invalid_argument("HNSW centroids must not be null");
    }
    if (num_clusters > std::numeric_limits<size_t>::max() / sizeof(float) / padded_dim_) {
        throw std::invalid_argument("HNSW centroids exceed addressable storage");
    }
    check_coordinates(centroids, num_clusters * dim_, dim_, "HNSW centroids");
    std::vector<float> scaled;
    if (metric_.cosine() && given) {
        scaled = index_detail::normalized_rows(centroids, num_clusters, dim_, 1);
        centroids = scaled.data();
    }

    // construct rotates centroids the same way, so both paths quantize identically.
    AlignedStorage rotated(
        memory::huge_page_allocate<char>(num_clusters * padded_dim_ * sizeof(float))
    );
    for (size_t i = 0; i < num_clusters; ++i) {
        rotator_->rotate(
            centroids + (i * dim_),
            reinterpret_cast<float*>(rotated.get()) + (i * padded_dim_)
        );
    }
    centroids_memory_ = std::move(rotated);
    num_clusters_ = num_clusters;
}

void HierarchicalNSW::train(
    size_t num_clusters,
    size_t num_points,
    const float* data,
    const rabitqkmeans::RaBitQKMeansParameters& cp
) {
    if (level0_record_bytes_ == 0) {
        throw std::logic_error("HNSW index must be initialized before training");
    }
    if (num_stored_points_ != 0) {
        throw std::logic_error("HNSW cannot retrain an index with points");
    }
    if (num_clusters == 0 || num_clusters > buffer::kSearchBufferMaxPointCount) {
        throw std::invalid_argument("HNSW cluster count is out of range");
    }
    if (data == nullptr) {
        throw std::invalid_argument("HNSW training data must not be null");
    }
    if (num_points < num_clusters) {
        throw std::invalid_argument("HNSW training needs at least num_clusters points");
    }
    if (num_points > std::numeric_limits<size_t>::max() / sizeof(float) / dim_) {
        throw std::invalid_argument("HNSW training data exceeds addressable storage");
    }
    // k-means checks the data for finite, in-range coordinates in parallel with
    // the bound check_coordinates uses; set_centroids checks its centroids. The cosine
    // metric checks the data before normalizing it, as add does.
    std::vector<float> normalized;
    if (metric_.cosine()) {
        check_coordinates(data, num_points * dim_, dim_, "HNSW training data");
        normalized = index_detail::normalized_rows(data, num_points, dim_, cp.num_threads);
        data = normalized.data();
    }
    rabitqkmeans::RaBitQKMeans kmeans(dim_, num_clusters, cp);
    kmeans.train_centroids(num_points, data);
    set_centroids_impl(num_clusters, kmeans.centroids.data(), /*given=*/false);
}

template <class Distance>
PID HierarchicalNSW::greedy_descend(
    PID current_id, int from_level, int to_level, Distance distance
) {
    float current_distance = distance(current_id);
    for (int level = from_level; level > to_level; --level) {
        bool changed = true;
        while (changed) {
            changed = false;
            std::unique_lock<std::mutex> lock(link_list_locks_[current_id]);
            const PID* links = upper_layer_links(current_id, level);
            const size_t num_neighbors = link_count(links);
            const PID* neighbors = links + 1;
            for (size_t i = 0; i < num_neighbors; ++i) {
                PID candidate_id = neighbors[i];
                assert(candidate_id < num_stored_points_);
                float candidate_distance = distance(candidate_id);
                if (candidate_distance < current_distance) {
                    current_distance = candidate_distance;
                    current_id = candidate_id;
                    changed = true;
                }
            }
        }
    }
    return current_id;
}

template <class Distance, class Prefetch>
maxheap<std::pair<float, PID>> HierarchicalNSW::search_layer(
    PID entry_point_id, int level, Distance distance, Prefetch prefetch
) {
    auto visited = visited_set_pool_->acquire();

    maxheap<std::pair<float, PID>> top_candidates;
    minheap<std::pair<float, PID>> candidate_set;

    float dist_k = distance(entry_point_id);
    top_candidates.emplace(dist_k, entry_point_id);
    candidate_set.emplace(dist_k, entry_point_id);
    visited->set(entry_point_id);

    while (!candidate_set.empty()) {
        std::pair<float, PID> current = candidate_set.top();
        if (current.first > dist_k && top_candidates.size() == ef_construction_) {
            break;
        }
        candidate_set.pop();

        PID current_id = current.second;
        std::unique_lock<std::mutex> lock(link_list_locks_[current_id]);

        const PID* links =
            (level == 0) ? level0_links(current_id) : upper_layer_links(current_id, level);
        const size_t num_neighbors = link_count(links);
        const PID* neighbors = links + 1;

        // Slots beyond the link count hold stale or unwritten IDs.
        for (size_t j = 0; j < std::min<size_t>(2, num_neighbors); ++j) {
            prefetch(neighbors[j]);
        }

        for (size_t j = 0; j < num_neighbors; ++j) {
            PID candidate_id = neighbors[j];
            assert(candidate_id < num_stored_points_);
            if (visited->get(candidate_id)) {
                continue;
            }
            visited->set(candidate_id);

            if (j < num_neighbors - 1) {
                prefetch(*(neighbors + j + 1));
            }

            float candidate_distance = distance(candidate_id);
            if (top_candidates.size() < ef_construction_ || dist_k > candidate_distance) {
                candidate_set.emplace(candidate_distance, candidate_id);
                top_candidates.emplace(candidate_distance, candidate_id);
                if (top_candidates.size() > ef_construction_) {
                    top_candidates.pop();
                }
                if (!top_candidates.empty()) {
                    dist_k = top_candidates.top().first;
                }
            }
        }
    }
    visited_set_pool_->release(std::move(visited));
    return top_candidates;
}

void HierarchicalNSW::add_point(
    PID new_node_id, PID cluster_id, const quant::RabitqConfig& config
) {
    const int node_level =
        point_level(seed_.value_or(kSeedlessLevelSeed), level_multiplier_, new_node_id);

    // Insertion lock protocol, shared with add_point_quant and documented in
    // docs/development/indexes.md ("HNSW insertion locks"):
    // - node_lock is held for the whole insertion. While holding it, the insertion takes
    //   at most one other node mutex at a time: one per visited node in greedy_descend
    //   and search_layer, one per selected neighbor in mutually_connect.
    // - This cannot deadlock because layers are processed from the top down, and the new
    //   node becomes reachable on layer L only after its own search of layer L. An
    //   insertion waiting on layer L therefore waits only for insertions that searched L
    //   earlier, and those never wait for it: they chose their layer-L neighbors before
    //   it became reachable on L, and it is not yet reachable on any lower layer.
    // - entry_point_mutex_ is taken next, while the new node is still unreachable, and
    //   is held to the end only when the node raises the top layer. An insertion waiting
    //   for it holds only its own unreachable node, so no cycle can form.
    std::unique_lock<std::mutex> node_lock(link_list_locks_[new_node_id]);

    element_levels_[new_node_id] = node_level;
    std::unique_lock<std::mutex> entry_point_lock(*entry_point_mutex_);
    int previous_max_level = max_level_;
    PID current_id = entry_point_id_;
    if (node_level <= previous_max_level) {
        entry_point_lock.unlock();
    }

    // Initialize the new record.
    std::memset(
        data_level0_memory_.get() + (new_node_id * level0_record_bytes_),
        0,
        level0_record_bytes_
    );

    // Initialisation of label and cluster id
    set_external_label(new_node_id, new_node_id);
    set_raw_cluster_id(new_node_id, cluster_id);

    // Quantize raw data and initialize quantized data
    std::vector<float> rotated_data(padded_dim_);
    rotator_->rotate(construction_data_ + (new_node_id * dim_), rotated_data.data());
    quant::quantize_split_single(
        rotated_data.data(),
        reinterpret_cast<float*>(centroids_memory_.get()) + (cluster_id * padded_dim_),
        padded_dim_,
        ex_bits_,
        bin_data(new_node_id),
        ex_data(new_node_id),
        metric_.kernel(),
        config
    );

    // If the current vertex is at level >0, it needs some space to store the extra edges.
    if (node_level > 0) {
        link_lists_[new_node_id].reset(
            static_cast<char*>(std::malloc((upper_layer_links_bytes_ * node_level) + 1))
        );
        if (link_lists_[new_node_id] == nullptr) {
            throw std::bad_alloc();
        }
        std::memset(
            link_lists_[new_node_id].get(), 0, (upper_layer_links_bytes_ * node_level) + 1
        );
    }

    if (current_id != kPidMax) {
        const auto distance = [this, new_node_id](PID id) {
            return raw_distance(id, new_node_id);
        };
        const auto prefetch = [this](PID id) {
            memory::mem_prefetch_l1(
                reinterpret_cast<const char*>(construction_data_ + (id * dim_)),
                padded_dim_ / 16
            );
        };
        if (node_level < previous_max_level) {
            current_id =
                greedy_descend(current_id, previous_max_level, node_level, distance);
        }

        for (int level = std::min(node_level, previous_max_level); level >= 0; --level) {
            maxheap<std::pair<float, PID>> top_candidates =
                search_layer(current_id, level, distance, prefetch);
            current_id = mutually_connect_new_element(new_node_id, top_candidates, level);
        }
    }

    // A taller node becomes the entry point; entry_point_lock is still held then.
    if (node_level > previous_max_level) {
        entry_point_id_ = new_node_id;
        max_level_ = node_level;
    }
}

namespace {
template <class Distance, class SamePoint>
void prune_neighbors(
    maxheap<std::pair<float, PID>>& top_candidates,
    size_t M,
    Distance distance,
    SamePoint same_point
) {
    if (top_candidates.size() < M) {
        return;
    }

    // Closest first and, at equal distance, larger ID first, as in hnswlib. Smaller IDs
    // first would link every copy of a repeated vector to the same few earliest copies.
    using Candidate = std::pair<float, PID>;
    struct Farther {
        bool operator()(const Candidate& a, const Candidate& b) const noexcept {
            return a.first > b.first || (a.first == b.first && a.second < b.second);
        }
    };
    std::priority_queue<Candidate, std::vector<Candidate>, Farther> closest_first;
    std::vector<std::pair<float, PID>> selected;
    selected.reserve(M);
    // Per selected neighbor: whether its distance to itself is known, and that distance.
    std::vector<std::pair<bool, float>> selected_self;
    selected_self.reserve(M);
    // Copies of a vector never prune each other, so a large group of them would fill the
    // list and leave no link out of the group. max_coinciding limits the additional
    // neighbors that coincide with an already selected one. The first one selected from a
    // group does not count, so a group can take 1 + M / 2 slots, which still fills a list
    // of size M = 2.
    const size_t max_coinciding = M / 2;
    size_t num_coinciding = 0;
    while (!top_candidates.empty()) {
        closest_first.emplace(top_candidates.top());
        top_candidates.pop();
    }

    while (!closest_first.empty()) {
        if (selected.size() >= M) {
            break;
        }
        std::pair<float, PID> current_pair = closest_first.top();
        float query_distance = current_pair.first;
        closest_first.pop();

        // Compare the stored values, not the distances: a point is not at distance 0 from
        // itself for inner product, and distances between stored codes are estimates that
        // depend on which side is the query. Copies tie in query_distance, which rules out
        // most pairs.
        bool handled_copy = false;
        for (size_t i = 0; i < selected.size(); ++i) {
            if (selected[i].first == query_distance &&
                same_point(selected[i].second, current_pair.second)) {
                if (num_coinciding < max_coinciding) {
                    // All copies share the distance to the selected one, so compute it once
                    // per group. If it is below query_distance, the group is not at the
                    // query: prune the copy as usual, without counting it.
                    if (!selected_self[i].first) {
                        selected_self[i] = {
                            true, distance(selected[i].second, selected[i].second)};
                    }
                    if (!(selected_self[i].second < query_distance)) {
                        ++num_coinciding;
                        const auto self = selected_self[i];
                        selected.push_back(current_pair);
                        selected_self.push_back(self);
                    }
                }
                handled_copy = true;
                break;
            }
        }
        if (handled_copy) {
            continue;
        }

        bool keep = true;
        for (std::pair<float, PID> selected_pair : selected) {
            float current_distance = distance(selected_pair.second, current_pair.second);
            if (current_distance < query_distance) {
                keep = false;
                break;
            }
        }
        if (keep) {
            selected.push_back(current_pair);
            selected_self.emplace_back(false, 0.0F);
        }
    }

    for (std::pair<float, PID> current_pair : selected) {
        top_candidates.emplace(current_pair);
    }
}
}  // namespace

template <class Distance, class ReverseEdgeDistance, class SamePoint>
PID HierarchicalNSW::mutually_connect(
    PID new_node_id,
    maxheap<std::pair<float, PID>>& top_candidates,
    int level,
    Distance distance,
    ReverseEdgeDistance reverse_edge_distance,
    SamePoint same_point
) {
    size_t max_degree = level > 0 ? upper_layer_max_degree_ : base_layer_max_degree_;
    prune_neighbors(top_candidates, M_, distance, same_point);
    if (top_candidates.size() > M_) {
        throw std::runtime_error("HNSW pruning must not return more than M candidates");
    }

    std::vector<PID> selected_neighbors;
    selected_neighbors.reserve(M_);
    while (!top_candidates.empty()) {
        selected_neighbors.push_back(top_candidates.top().second);
        top_candidates.pop();
    }
    if (selected_neighbors.empty()) {
        throw std::runtime_error("HNSW selected no neighbors for the new element");
    }
    PID next_closest_entry_point = selected_neighbors.back();

    {
        PID* new_links = (level == 0) ? level0_links(new_node_id)
                                      : upper_layer_links(new_node_id, level);
        if (*new_links > 0) {
            throw std::runtime_error("HNSW new element must have an empty link list");
        }

        set_link_count(new_links, selected_neighbors.size());
        auto* neighbors = new_links + 1;
        for (size_t i = 0; i < selected_neighbors.size(); ++i) {
            if (neighbors[i] != 0) {
                throw std::runtime_error("HNSW new element link list is not zeroed");
            }
            if (level > element_levels_[selected_neighbors[i]]) {
                throw std::runtime_error("HNSW cannot link on a nonexistent level");
            }
            neighbors[i] = selected_neighbors[i];
        }
    }

    for (auto selected_neighbor : selected_neighbors) {
        std::unique_lock<std::mutex> lock(link_list_locks_[selected_neighbor]);

        PID* neighbor_links = (level == 0) ? level0_links(selected_neighbor)
                                           : upper_layer_links(selected_neighbor, level);
        size_t neighbor_degree = link_count(neighbor_links);

        if (neighbor_degree > max_degree) {
            throw std::runtime_error("HNSW neighbor degree exceeds the layer maximum");
        }
        if (selected_neighbor == new_node_id) {
            throw std::runtime_error("HNSW cannot connect an element to itself");
        }
        if (level > element_levels_[selected_neighbor]) {
            throw std::runtime_error("HNSW cannot link on a nonexistent level");
        }

        auto* neighbors = neighbor_links + 1;

        bool already_linked = false;
        for (size_t j = 0; j < neighbor_degree; ++j) {
            if (neighbors[j] == new_node_id) {
                already_linked = true;
                break;
            }
        }

        if (!already_linked) {
            if (neighbor_degree < max_degree) {
                neighbors[neighbor_degree] = new_node_id;
                set_link_count(neighbor_links, neighbor_degree + 1);
            } else {
                float new_neighbor_distance = reverse_edge_distance(selected_neighbor);
                maxheap<std::pair<float, PID>> candidates;
                candidates.emplace(new_neighbor_distance, new_node_id);
                for (size_t j = 0; j < neighbor_degree; ++j) {
                    candidates.emplace(
                        distance(neighbors[j], selected_neighbor), neighbors[j]
                    );
                }

                prune_neighbors(candidates, max_degree, distance, same_point);

                int new_degree = 0;
                while (!candidates.empty()) {
                    neighbors[new_degree] = candidates.top().second;
                    candidates.pop();
                    ++new_degree;
                }
                set_link_count(neighbor_links, new_degree);
            }
        }
    }

    return next_closest_entry_point;
}

PID HierarchicalNSW::mutually_connect_new_element(
    PID new_node_id, maxheap<std::pair<float, PID>>& top_candidates, int level
) {
    return mutually_connect(
        new_node_id,
        top_candidates,
        level,
        [this](PID target, PID query) { return raw_distance(target, query); },
        // Preserve the original operand order for a newly proposed reverse edge.
        [this, new_node_id](PID neighbor) { return raw_distance(neighbor, new_node_id); },
        [this](PID a, PID b) {
            const float* row_a = construction_data_ + (a * dim_);
            const float* row_b = construction_data_ + (b * dim_);
            return std::equal(row_a, row_a + dim_, row_b);
        }
    );
}

void HierarchicalNSW::check_searchable(size_t k) const {
    if (level0_record_bytes_ == 0) {
        throw std::logic_error("HNSW index must be initialized before search");
    }
    if (k == 0) {
        throw std::invalid_argument("HNSW k must be greater than zero");
    }
}

void HierarchicalNSW::check_queries(const float* queries, size_t num_queries) const {
    if (num_queries != 0) {
        if (queries == nullptr) {
            throw std::invalid_argument("HNSW search queries must not be null");
        }
        check_coordinates(queries, num_queries * dim_, dim_, "HNSW search queries");
    }
}

std::vector<std::pair<float, PID>> HierarchicalNSW::search_one(
    const float* query, size_t k, size_t ef_search
) const {
    std::vector<float> rotated_query(padded_dim_);
    std::vector<float> normalized_query;
    if (metric_.cosine()) {
        normalized_query.resize(dim_);
        index_detail::normalize_vector(query, normalized_query.data(), dim_);
        query = normalized_query.data();
    }
    rotator_->rotate(query, rotated_query.data());
    return detail::search_knn_sorted(
        *this, rotated_query.data(), k, std::max(ef_search, k)
    );
}

std::vector<std::vector<std::pair<float, PID>>> HierarchicalNSW::search(
    const float* queries, size_t num_queries, size_t k, size_t ef_search, size_t num_threads
) const {
    check_searchable(k);
    check_queries(queries, num_queries);
    std::vector<std::vector<std::pair<float, PID>>> results(num_queries);
    index_detail::parallel_for(
        0,
        num_queries,
        num_threads,
        [&](size_t index, size_t /*thread*/) {
            results[index] = search_one(queries + (index * dim_), k, ef_search);
        },
        /*reuse_workers=*/true
    );
    return results;
}

void HierarchicalNSW::search(
    const float* queries,
    size_t num_queries,
    size_t k,
    size_t ef_search,
    size_t num_threads,
    Id* ids,
    float* distances
) const {
    check_searchable(k);
    if (num_queries == 0) {
        return;
    }
    if (ids == nullptr) {
        throw std::invalid_argument("HNSW search ids must not be null");
    }
    if (num_queries > std::numeric_limits<size_t>::max() / sizeof(Id) / k) {
        throw std::length_error("HNSW query batch is too large");
    }
    check_queries(queries, num_queries);
    index_detail::parallel_for(
        0,
        num_queries,
        num_threads,
        [&](size_t index, size_t /*thread*/) {
            const auto found = search_one(queries + (index * dim_), k, ef_search);
            Id* query_ids = ids + (index * k);
            for (size_t j = 0; j < k; ++j) {
                query_ids[j] = j < found.size() ? static_cast<Id>(found[j].second) : kNoId;
            }
            if (distances != nullptr) {
                float* query_distances = distances + (index * k);
                for (size_t j = 0; j < k; ++j) {
                    query_distances[j] = j < found.size()
                                             ? found[j].first
                                             : std::numeric_limits<float>::infinity();
                }
            }
        },
        /*reuse_workers=*/true
    );
}

std::vector<std::pair<float, PID>> HierarchicalNSW::search_knn_sorted_with(
    detail::SearchLayersFn search_layers,
    const float* rotated_query,
    size_t k,
    size_t ef_search
) const {
    std::vector<std::pair<float, PID>> result;
    if (num_stored_points_ == 0) {
        return result;
    }
    if (ef_search == 0) {
        ef_search = kDefaultEfSearch;
    }
    // No candidate pool can hold more distinct points than are stored, so a huge
    // ef_search must not turn into a huge allocation.
    ef_search = std::min(ef_search, num_stored_points_);

    SplitSingleQuery<float> query_wrapper(
        rotated_query, padded_dim_, ex_bits_, query_config_, metric_.kernel()
    );

    // Preprocess - get the distance from query to all centroids
    std::vector<float> q_to_centroids(num_clusters_);

    if (metric_.kernel() == METRIC_L2) {
        for (size_t i = 0; i < num_clusters_; ++i) {
            q_to_centroids[i] = std::sqrt(raw_dist_func_(
                rotated_query,
                reinterpret_cast<const float*>(centroids_memory_.get()) + (i * padded_dim_),
                padded_dim_
            ));
        }
    } else if (metric_.kernel() == METRIC_IP) {
        q_to_centroids.resize(2 * num_clusters_);
        // First half stores dot(query, centroid); second half stores ||query - centroid||.
        for (size_t i = 0; i < num_clusters_; ++i) {
            q_to_centroids[i] = dot_product(
                rotated_query,
                reinterpret_cast<const float*>(centroids_memory_.get()) + (i * padded_dim_),
                padded_dim_
            );
            q_to_centroids[i + num_clusters_] = std::sqrt(euclidean_sqr(
                rotated_query,
                reinterpret_cast<const float*>(centroids_memory_.get()) + (i * padded_dim_),
                padded_dim_
            ));
        }
    }

    auto visited = visited_set_pool_->acquire();
    // Keep the ef_search best estimates in a bounded sorted buffer.
    buffer::SearchBuffer<float> search_pool(
        std::min(std::max(ef_search, k), num_stored_points_)
    );
    std::vector<AnnCandidate<float>> nearest(k);
    const size_t num_results = search_layers(
        *this,
        query_wrapper,
        q_to_centroids.data(),
        *visited,
        search_pool,
        k,
        nearest.data()
    );
    visited_set_pool_->release(std::move(visited));

    result.reserve(num_results);
    for (size_t i = 0; i < num_results; ++i) {
        result.emplace_back(nearest[i].distance, nearest[i].id);
    }
    // Candidate selection uses distance only. Preserve that selection, then match
    // the former heap's (distance, label) ordering within each tie group.
    for (auto first = result.begin(); first != result.end();) {
        auto last = first + 1;
        while (last != result.end() && last->first == first->first) {
            ++last;
        }
        std::sort(first, last);
        first = last;
    }
    return result;
}

size_t HierarchicalNSW::remove(const PID* labels, size_t num_points) {
    if (data_level0_memory_ == nullptr || centroids_memory_ == nullptr ||
        rotator_ == nullptr || num_clusters_ == 0) {
        throw std::logic_error("HNSW index must be constructed or loaded before remove");
    }
    check_writable("remove");
    if (num_points == 0) {
        return 0;
    }
    if (labels == nullptr) {
        throw std::invalid_argument("HNSW remove labels must not be null");
    }

    // Check every label before marking any point, so an unknown label removes nothing.
    for (size_t i = 0; i < num_points; ++i) {
        if (labels[i] >= num_stored_points_) {
            throw std::invalid_argument("HNSW remove label is not in the index");
        }
    }

    size_t removed = 0;
    for (size_t i = 0; i < num_points; ++i) {
        const PID internal_id = labels[i];
        if (!is_removed(internal_id)) {
            const PID marked = raw_cluster_id(internal_id) | kRemovedMask;
            set_raw_cluster_id(internal_id, marked);
            ++removed;
        }
    }
    num_removed_ += removed;
    return removed;
}

PID HierarchicalNSW::cluster_id_of(PID label) const {
    if (data_level0_memory_ == nullptr) {
        throw std::logic_error(
            "HNSW index must be constructed or loaded before cluster lookup"
        );
    }
    if (label >= num_stored_points_) {
        throw std::invalid_argument("HNSW label is not in the index");
    }
    return stored_cluster_id(label);
}

// Code per dimension is (sign << ex_bits) + ex, up to nine bits, scaled by
// f_rescale_ex.
void HierarchicalNSW::reconstruct_rotated(PID internal_id, float* rotated) const {
    thread_local std::vector<uint16_t> combined;
    thread_local std::vector<uint8_t> ex_codes;
    combined.resize(padded_dim_);

    const ConstBinDataMap<float> bin(bin_data(internal_id), padded_dim_);
    quant::rabitq_impl::unpack_sign_bits(bin.bin_code(), padded_dim_, combined.data());

    const auto* centroid = reinterpret_cast<const float*>(centroids_memory_.get()) +
                           (stored_cluster_id(internal_id) * padded_dim_);

    if (ex_bits_ == 0) {
        quant::reconstruct_full_vec<float, uint16_t>(
            combined.data(),
            centroid,
            padded_dim_,
            1,
            bin.f_rescale(),
            rotated,
            metric_.kernel()
        );
        return;
    }

    ex_codes.resize(padded_dim_);
    const ConstExDataMap<float> ex(ex_data(internal_id), padded_dim_, ex_bits_);
    quant::rabitq_impl::ex_bits::unpacking_rabitqplus_code(
        ex.ex_code(), ex_codes.data(), padded_dim_, ex_bits_
    );
    for (size_t d = 0; d < padded_dim_; ++d) {
        combined[d] = static_cast<uint16_t>((combined[d] << ex_bits_) + ex_codes[d]);
    }

    quant::reconstruct_full_vec<float, uint16_t>(
        combined.data(),
        centroid,
        padded_dim_,
        ex_bits_ + 1,
        ex.f_rescale_ex(),
        rotated,
        metric_.kernel()
    );
}

// Only `query` is reconstructed; `target` is scored from its codes, as QGBuilder
// does. Callers hold `query` fixed across a loop, so it is prepared once.
float HierarchicalNSW::quantized_distance(
    PID target, PID query, detail::QuantQuery& cached
) const {
    if (cached.id != query || !cached.prepared.has_value()) {
        cached.rotated.resize(padded_dim_);
        reconstruct_rotated(query, cached.rotated.data());
        cached.prepared.emplace(
            cached.rotated.data(), padded_dim_, ex_bits_, query_config_, metric_.kernel()
        );
        cached.id = query;
    }

    const auto* centroid = reinterpret_cast<const float*>(centroids_memory_.get()) +
                           (stored_cluster_id(target) * padded_dim_);
    const float dist_sqr = euclidean_sqr(cached.rotated.data(), centroid, padded_dim_);
    const float g_error = std::sqrt(dist_sqr);
    const float g_add = (metric_.kernel() == METRIC_IP)
                            ? -dot_product(cached.rotated.data(), centroid, padded_dim_)
                            : dist_sqr;

    if (ex_bits_ == 0) {
        return estimate_split_single(
                   bin_data(target), *cached.prepared, padded_dim_, g_add, g_error
        )
            .distance;
    }
    return estimate_split_single_full(
               bin_data(target),
               ex_data(target),
               ip_func_,
               *cached.prepared,
               padded_dim_,
               ex_bits_,
               g_add,
               g_error
    )
        .distance;
}

PID HierarchicalNSW::mutually_connect_quant(
    PID new_node_id,
    maxheap<std::pair<float, PID>>& top_candidates,
    int level,
    detail::QuantQuery& query
) {
    return mutually_connect(
        new_node_id,
        top_candidates,
        level,
        [this, &query](PID target, PID source) {
            return quantized_distance(target, source, query);
        },
        // Quantized scoring is directional: reconstruct the existing neighbor.
        [this, new_node_id, &query](PID neighbor) {
            return quantized_distance(new_node_id, neighbor, query);
        },
        // Codes are relative to a centroid, and with one bit there is no ex data.
        [this](PID a, PID b) {
            return stored_cluster_id(a) == stored_cluster_id(b) &&
                   std::memcmp(bin_data(a), bin_data(b), bin_data_bytes_) == 0 &&
                   (ex_data_bytes_ == 0 ||
                    std::memcmp(ex_data(a), ex_data(b), ex_data_bytes_) == 0);
        }
    );
}

// The slot, the level and the link list are all decided by the caller, so this
// can run on many threads at once and the labels do not depend on their order.
void HierarchicalNSW::add_point_quant(
    PID new_node_id, int node_level, LinkStorage& link_list, detail::QuantQuery& query
) {
    // Same lock protocol as add_point.
    std::unique_lock<std::mutex> node_lock(link_list_locks_[new_node_id]);

    std::unique_lock<std::mutex> entry_point_lock(*entry_point_mutex_);
    int previous_max_level = max_level_;
    PID current_id = entry_point_id_;
    if (node_level <= previous_max_level) {
        entry_point_lock.unlock();
    }
    const PID previous_entry_point = current_id;

    link_lists_[new_node_id] = std::move(link_list);
    element_levels_[new_node_id] = node_level;

    try {
        if (current_id != kPidMax) {
            const auto distance = [this, new_node_id, &query](PID id) {
                return quantized_distance(id, new_node_id, query);
            };
            if (node_level < previous_max_level) {
                current_id =
                    greedy_descend(current_id, previous_max_level, node_level, distance);
            }

            for (int level = std::min(node_level, previous_max_level); level >= 0;
                 --level) {
                maxheap<std::pair<float, PID>> top_candidates =
                    search_layer(current_id, level, distance, [](PID) {});
                current_id =
                    mutually_connect_quant(new_node_id, top_candidates, level, query);
            }
        }

        if (node_level > previous_max_level) {
            entry_point_id_ = new_node_id;
            max_level_ = node_level;
        }
    } catch (...) {
        // Upper layers may already expose this node. Keep a route to the old
        // graph if base-layer linking was interrupted before choosing neighbors.
        PID* base_links = level0_links(new_node_id);
        if (previous_entry_point != kPidMax && link_count(base_links) == 0) {
            base_links[1] = previous_entry_point;
            set_link_count(base_links, 1);
        }
        // An interrupted promotion has no incoming links above the previous
        // maximum level. Discard those levels so save/load sees a valid graph.
        if (node_level > previous_max_level) {
            element_levels_[new_node_id] = std::max(0, previous_max_level);
            if (element_levels_[new_node_id] == 0) {
                link_lists_[new_node_id].reset();
            }
        }
        throw;
    }
}

// A capacity change reallocates the level-0 block, invalidating pointers into it.
// This must not run while another thread searches; equal capacity is a no-op.
void HierarchicalNSW::resize(size_t new_max_elements) {
    if (level0_record_bytes_ == 0) {
        throw std::logic_error("HNSW index must be initialized before resize");
    }
    check_writable("resize");
    if (new_max_elements == 0) {
        throw std::invalid_argument("HNSW resize capacity must be greater than zero");
    }
    if (new_max_elements < num_stored_points_) {
        throw std::invalid_argument("HNSW resize capacity is below the element count");
    }
    if (new_max_elements > buffer::kSearchBufferMaxPointCount) {
        throw std::invalid_argument("HNSW resize capacity exceeds the supported ID range");
    }
    if (new_max_elements == max_elements_) {
        return;
    }
    if (new_max_elements > std::numeric_limits<size_t>::max() / level0_record_bytes_) {
        throw std::invalid_argument("HNSW resize capacity exceeds addressable storage");
    }

    // Everything new is built before anything old is released, so a failure
    // leaves the index as it was. realloc is not an option: the level-0 block
    // comes from aligned_alloc, which realloc does not keep aligned.
    const size_t level0_bytes = new_max_elements * level0_record_bytes_;
    AlignedStorage level0(memory::huge_page_allocate<char>(level0_bytes));
    std::memset(level0.get(), 0, level0_bytes);
    std::memcpy(
        level0.get(), data_level0_memory_.get(), num_stored_points_ * level0_record_bytes_
    );

    std::vector<LinkStorage> links;
    links.reserve(new_max_elements);

    std::vector<int> levels(new_max_elements);
    std::copy_n(element_levels_.begin(), num_stored_points_, levels.begin());
    std::vector<std::mutex> locks(new_max_elements);
    auto pool = std::make_unique<VisitedSetPool>(1, new_max_elements);

    // All potentially throwing work is complete. Moving the live owners into
    // reserved slots cannot allocate or throw; unused capacity stays uninitialized.
    for (auto& link : link_lists_) {
        links.push_back(std::move(link));
    }
    data_level0_memory_ = std::move(level0);
    link_lists_ = std::move(links);
    element_levels_.swap(levels);
    link_list_locks_.swap(locks);
    visited_set_pool_ = std::move(pool);
    max_elements_ = new_max_elements;
}

std::vector<PID> HierarchicalNSW::add(
    const float* data,
    size_t num_points,
    const PID* cluster_ids,
    bool fast_quantization,
    size_t num_threads
) {
    if (data_level0_memory_ == nullptr || centroids_memory_ == nullptr ||
        rotator_ == nullptr || num_clusters_ == 0) {
        throw std::logic_error(
            "HNSW index must be trained, constructed or loaded before add"
        );
    }
    check_writable("add");
    if (num_points == 0) {
        return {};
    }
    if (data == nullptr) {
        throw std::invalid_argument("HNSW add inputs must not be null");
    }
    if (num_points > max_elements_ - num_stored_points_) {
        throw std::invalid_argument("HNSW add exceeds the remaining capacity");
    }
    if (num_points > buffer::kSearchBufferMaxPointCount - num_stored_points_) {
        throw std::invalid_argument("HNSW add point count exceeds the supported ID range");
    }
    check_coordinates(data, num_points * dim_, dim_, "HNSW add data");
    std::vector<float> normalized;
    if (metric_.cosine()) {
        normalized = index_detail::normalized_rows(data, num_points, dim_, num_threads);
        data = normalized.data();
    }
    std::vector<PID> labels(num_points);
    // Either the caller names the cluster of every point, or each one goes to its
    // nearest centroid, ordered the way a query is routed.
    std::vector<PID> assigned(num_points, 0);
    if (cluster_ids != nullptr) {
        for (size_t i = 0; i < num_points; ++i) {
            if (cluster_ids[i] >= num_clusters_) {
                throw std::invalid_argument("HNSW cluster ID is out of range");
            }
            assigned[i] = cluster_ids[i];
        }
    } else {
        const auto* centroids = reinterpret_cast<const float*>(centroids_memory_.get());
        index_detail::parallel_for(0, num_points, num_threads, [&](size_t i, size_t) {
            std::vector<float> rotated(padded_dim_);
            rotator_->rotate(data + (i * dim_), rotated.data());
            float best = std::numeric_limits<float>::max();
            for (size_t c = 0; c < num_clusters_; ++c) {
                const float dist = raw_dist_func_(
                    rotated.data(), centroids + (c * padded_dim_), padded_dim_
                );
                if (dist < best) {
                    best = dist;
                    assigned[i] = static_cast<PID>(c);
                }
            }
        });
    }

    if (num_stored_points_ == 0) {
        // The exact vectors are at hand, so link them as construct would.
        link_exact(num_points, data, assigned.data(), num_threads, fast_quantization);
        std::iota(labels.begin(), labels.end(), PID{0});
        return labels;
    }

    quant::RabitqConfig config;
    if (fast_quantization) {
        config = quant::faster_config(padded_dim_, ex_bits_ + 1);
    }

    // Point i gets label first + i below; add is not called concurrently, so the count
    // cannot change in between.
    const size_t first_label = num_stored_points_;
    std::vector<int> levels(num_points);
    for (size_t i = 0; i < num_points; ++i) {
        levels[i] = point_level(
            seed_.value_or(kSeedlessLevelSeed),
            level_multiplier_,
            static_cast<PID>(first_label + i)
        );
    }

    // Every link list is allocated before any of them is installed, so running
    // out of memory leaves the index untouched.
    std::vector<LinkStorage> link_lists;
    link_lists.reserve(num_points);
    for (size_t i = 0; i < num_points; ++i) {
        char* raw = nullptr;
        if (levels[i] > 0) {
            raw = static_cast<char*>(
                std::calloc(1, (upper_layer_links_bytes_ * levels[i]) + 1)
            );
            if (raw == nullptr) {
                throw std::bad_alloc();
            }
        }
        link_lists.emplace_back(raw);
    }

    const size_t num_workers = std::min(resolve_num_threads(num_threads), num_points);
    std::vector<detail::QuantQuery> queries(num_workers);

    // Prepare every code before publishing the slots. If quantization or worker
    // creation fails, the graph and point count are unchanged.
    index_detail::parallel_for(0, num_points, num_threads, [&](size_t i, size_t) {
        const auto id = static_cast<PID>(first_label + i);
        labels[i] = id;
        std::memset(
            data_level0_memory_.get() + (id * level0_record_bytes_), 0, level0_record_bytes_
        );
        set_external_label(id, id);
        set_raw_cluster_id(id, assigned[i]);
        std::vector<float> rotated_data(padded_dim_);
        rotator_->rotate(data + (i * dim_), rotated_data.data());
        quant::quantize_split_single(
            rotated_data.data(),
            reinterpret_cast<float*>(centroids_memory_.get()) + (assigned[i] * padded_dim_),
            padded_dim_,
            ex_bits_,
            bin_data(id),
            ex_data(id),
            metric_.kernel(),
            config
        );
    });
    // Unstarted inserts are valid level-0 nodes with owned codes. Their
    // upper-layer lists remain under RAII until an insert takes ownership.
    link_lists_.resize(num_stored_points_ + num_points);
    for (size_t i = 0; i < num_points; ++i) {
        element_levels_[labels[i]] = 0;
    }
    num_stored_points_ += num_points;

    index_detail::parallel_for(0, num_points, num_workers, [&](size_t i, size_t thread) {
        add_point_quant(labels[i], levels[i], link_lists[i], queries[thread]);
    });

    return labels;
}

}  // namespace rabitqlib::hnsw
