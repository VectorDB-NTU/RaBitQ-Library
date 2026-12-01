#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <random>
#include <vector>

#include "rabitqlib/index/detail/visited_set.hpp"
#include "rabitqlib/index/symqg/qg.hpp"
#include "rabitqlib/index/types.hpp"

namespace rabitqlib::symqg {
inline constexpr size_t kMaxBsIter = 5;  // max iter for binary search of pruning bar
using CandidateList = std::vector<AnnCandidate<float>>;
// Owns temporary state for SymphonyQG initialization and refinement.
class QGBuilder {
    friend struct QGConstructionTestAccess;

   private:
    // Owned by QGBuilder and never persisted.
    struct BuildCache {
        std::vector<float> rotated_vectors;
        std::vector<QuantizedQuery> queries;
    };

    // Reset before scoring. The graph and optional cache must outlive this query.
    // Owns reconstruction/rotation scratch only when no cache can supply it.
    class BuildQuery {
        const QuantizedGraph<float>& graph_;
        const BuildCache* cache_;
        std::vector<float> storage_;
        const float* raw_ = nullptr;
        const float* rotated_ = nullptr;
        std::optional<QuantizedQuery> prepared_;

       public:
        explicit BuildQuery(
            const QuantizedGraph<float>& graph, const BuildCache* cache = nullptr
        );
        // Prepared pointers can borrow storage_; never copy their owner.
        BuildQuery(const BuildQuery&) = delete;
        BuildQuery& operator=(const BuildQuery&) = delete;

        void reset(PID internal_id);
        [[nodiscard]] float distance_to(PID target) const;
        // Raw scoring needs no rotation. Prepare it lazily for FastScan only.
        [[nodiscard]] const float* rotated_query();
    };

    QuantizedGraph<float>& qg_;
    size_t ef_construction_;  // size of search pool for indexing
    size_t num_workers_;
    size_t num_points_;
    size_t dim_;
    size_t max_degree_;  // degree bound for qg, multiple of 32
    QGInitialization initialization_ = QGInitialization::PiPNN;
    static constexpr size_t kMaxCandidatePoolSize = 750;
    static constexpr size_t kMaxPrunedSize = 300;
    // Striped locks bound reverse-edge collection memory independently of the point count.
    static constexpr size_t kLockStripes = 4096;
    std::vector<CandidateList> new_neighbors_;  // new neighbors for current iteration
    std::vector<uint32_t> degrees_;
    uint64_t build_token_ = 0;   // matches qg_.build_token_ while qg_ holds our build
    bool state_failed_ = false;  // a reset or refresh threw after changing state
    void check_graph_storage() const;
    uint32_t seed_;  // base seed for graph initialization
    std::optional<BuildCache> cache_;
    std::vector<CandidateList> reverse_buffer_;
    struct BuildWorker {
        VisitedSet visited;
        CandidateList candidates;
        CandidateList pruned;
        CandidateList completion_result;
        CandidateList successful_result;
        std::vector<float> rotated_neighbors;
        std::vector<PID> neighbor_ids;

        BuildWorker(size_t num_points, size_t visited_capacity);
    };
    std::vector<BuildWorker> workers_;

    const BuildCache* build_cache() const;
    void find_candidates(
        PID internal_id, CandidateList& results, VisitedSet& visited
    ) const;
    void random_init();
    void search_new_neighbors();
    void heuristic_prune(
        CandidateList& pool, CandidateList& selected, CandidateList* recorded
    );
    void add_reverse_edges(bool final_pass);
    void add_pruned_edges(
        const CandidateList& result,
        const CandidateList& pruned_list,
        CandidateList& new_result,
        float threshold
    );
    void complete_degree(PID internal_id, BuildWorker& worker);
    void run_pass(bool final_pass);
    void run_passes(size_t num_iter);
    void write_row(PID internal_id, BuildWorker& worker);
    void write_row(PID internal_id, const CandidateList& neighbors, BuildWorker& worker);

    void initialize_storage(const float* data);

    void initialize_seed(
        const float* data,
        const std::vector<size_t>& offsets,
        const std::vector<PID>& neighbors
    );

    QGBuilder(
        QuantizedGraph<float>& index,
        uint32_t ef_construction,
        size_t num_threads,
        uint32_t seed = std::random_device{}(),
        bool cache_vectors = false
    );

   public:
    explicit QGBuilder(
        QuantizedGraph<float>& index,
        uint32_t ef_construction,
        const float* data,
        size_t num_threads = std::numeric_limits<size_t>::max(),
        QGInitialization init = QGInitialization::PiPNN,
        uint32_t seed = std::random_device{}(),
        bool cache_vectors = false
    );

    // Preserve the seeded random-initialization overload used before PiPNN.
    QGBuilder(
        QuantizedGraph<float>& index,
        uint32_t ef_construction,
        const float* data,
        size_t num_threads,
        uint32_t seed,
        bool cache_vectors = false
    );

    /** Replace vectors and restart the selected initializer, retaining workspace.
     * Cached vectors and queries are owned; input may be released after reset.
     * If it throws after validation, refresh(), refine() and build() throw
     * std::logic_error until a later reset() succeeds.
     */
    void reset(const float* data);

    /** Move every vertex of a built raw-vector graph to data, keeping its edges.
     * Re-encodes each row's neighbor codes against the new positions and picks
     * the entry point again as build does; costs far
     * less than reset() plus build() when the vectors moved little; refine() or
     * build() may follow and rescore the kept edges at the new positions.
     * Rejected input (null or non-finite data, an unready or quantized graph, or
     * rows this builder did not write) leaves the graph unchanged. A failure
     * after validation leaves it unready with partly updated state; refresh(),
     * refine() and build() then throw std::logic_error until a reset() succeeds.
     */
    void refresh(const float* data);

    // One complete search/prune/reverse-edge/degree-completion iteration. Call
    // before serving a seeded graph: search() requires full final rows.
    void refine();

    // One refinement for PiPNN initialization, three passes for random init.
    void build();

    void build(size_t num_iter);

    [[nodiscard]] bool check_dup() const;

    [[nodiscard]] float avg_degree() const;
};

}  // namespace rabitqlib::symqg
