#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "layout.hpp"
#include "rabitqlib/core/metric.hpp"
#include "rabitqlib/core/types.hpp"
#include "rabitqlib/fastscan/query.hpp"
#include "rabitqlib/index/ivf_ssd/types.hpp"
#include "rabitqlib/utils/space.hpp"

// PointEncoder, PrefixQuery and RawQuery each serve one worker at a time.
namespace rabitqlib::ivf_ssd::detail {

// Estimate distance over padded_dim using only the first mem_dim sign bits.
struct PrefixFactors {
    float add = 0;
    float rescale = 0;
    float error = 0;
};

// Write padded_dim residuals (rotated_point - rotated_center), sign bits and
// centered values (bit - 0.5). Only strictly positive residuals set a bit.
PrefixFactors split_code(
    const float* rotated_point,
    const float* rotated_center,
    size_t padded_dim,
    size_t mem_dim,
    MetricType metric,
    int* bits,
    float* residual,
    float* centered
);

// The record that add keeps for each point until save. Fields are unaligned:
//
//   [u32 cluster_id][u64 id][f64 order_key][mem_dim / 8 prefix code bytes]
//   [f32 f_add][f32 f_rescale][f32 f_error][payload]
//
// The prefix code is packed for fastscan::pack_codes. The payload is the companion record
// for codes, or the point's dim values as added for raw vectors.
class KeptRecord {
   public:
    static constexpr size_t kClusterIdOffset = 0;
    static constexpr size_t kIdOffset = 4;
    static constexpr size_t kOrderKeyOffset = 12;
    static constexpr size_t kPrefixOffset = 20;

    explicit KeptRecord(const Layout& layout);

    [[nodiscard]] size_t bytes() const { return payload_offset() + payload_bytes_; }
    [[nodiscard]] size_t prefix_bytes() const { return prefix_bytes_; }
    [[nodiscard]] size_t factors_offset() const { return kPrefixOffset + prefix_bytes_; }
    [[nodiscard]] size_t payload_offset() const {
        return factors_offset() + 3 * sizeof(float);
    }
    [[nodiscard]] size_t payload_bytes() const { return payload_bytes_; }

    [[nodiscard]] static uint32_t cluster_id(const char* record);
    [[nodiscard]] static uint64_t id(const char* record);
    [[nodiscard]] static double order_key(const char* record);
    [[nodiscard]] static const uint8_t* prefix_code(const char* record) {
        return reinterpret_cast<const uint8_t*>(record + kPrefixOffset);
    }
    [[nodiscard]] PrefixFactors factors(const char* record) const;
    [[nodiscard]] const char* payload(const char* record) const {
        return record + payload_offset();
    }

   private:
    size_t prefix_bytes_ = 0;
    size_t payload_bytes_ = 0;
};

// Sort within each cluster by squared L2 distance or negative inner product
// in the original coordinates.
template <class T>
[[nodiscard]] double order_key(
    const T* point, const float* center, size_t dim, MetricType metric
);

// Order by key, then by ID.
[[nodiscard]] bool member_precedes(
    double first_key, uint64_t first_id, double second_key, uint64_t second_id
);

// The quantization config applies to the extra bits.
class PointEncoder {
   public:
    PointEncoder(
        const Layout& layout, MetricType metric, const quant::RabitqConfig& config
    );

    // The input point has dim elements and the rotated vectors have padded_dim floats.
    template <class T>
    void encode(
        const T* point,
        const float* rotated_point,
        const float* center,
        const float* rotated_center,
        uint32_t cluster_id,
        uint64_t id,
        char* record
    );

   private:
    Layout layout_;
    MetricType metric_;
    quant::RabitqConfig config_;
    KeptRecord record_;
    std::vector<int> bits_;
    std::vector<float> residual_;
    std::vector<float> centered_;
};

// Terms shared by all points in a probed cluster.
struct ProbeTerms {
    float residual_norm = 0;      // ||q' - c'||, which scales each point's error factor
    float query_centroid_ip = 0;  // <q', c'>; 0 under METRIC_L2
};

// METRIC_IP needs ||q'|| once per query.
[[nodiscard]] float query_norm(const float* rotated_query, size_t padded_dim);

// Distance follows the routing convention in routing.hpp. L2 ignores the norms.
[[nodiscard]] ProbeTerms probe_terms(
    MetricType metric,
    Routing routing,
    float distance,
    float query_norm,
    float center_norm,
    float center_sqr_norm
);

// A probe's additive term in each estimate, as SplitBatchQuery::set_g_add stores it.
[[nodiscard]] float probe_g_add(MetricType metric, const ProbeTerms& terms);

// FastScan lookup table and refinement correction. The rotated query is borrowed
// until the next reset.
class PrefixQuery {
   public:
    PrefixQuery() = default;

    // high_accuracy selects the 16-bit lookup table. Throws std::invalid_argument for a
    // non-finite query.
    void reset(
        const float* rotated_query,
        const Layout& layout,
        MetricType metric,
        bool high_accuracy
    );

    void set_probe(const ProbeTerms& terms);

    // Score one FastScan block under the current probe. Each output holds 32 floats:
    // estimated distances (squared L2, or 1 - dot), their lower bounds, and the prefix
    // inner products that refine() takes.
    void estimate(
        const char* block, float* estimated_distances, float* lower_bounds, float* ip_x0_qr
    ) const;

    // Refine the distance using the point's companion record and prefix inner product.
    // Pass the terms of the probe that found it, even if the scan has moved on.
    // Requires ex_bits > 0.
    [[nodiscard]] float refine(
        const char* record, const ProbeTerms& terms, float ip_x0_qr
    ) const;

    [[nodiscard]] const SplitBatchQuery<float>& batch_query() const {
        return query_wrapper_;
    }

   private:
    SplitBatchQuery<float> query_wrapper_;
    std::vector<float> lut_scratch_;
    std::vector<uint16_t> lut_u16_scratch_;
    const float* rotated_query_ = nullptr;
    size_t padded_dim_ = 0;
    size_t mem_dim_ = 0;
    size_t ssd_dim_ = 0;
    size_t ex_bits_ = 0;
    MetricType metric_ = METRIC_L2;
    bool high_accuracy_ = true;
    float kbxsumq_ = 0;
    ex_ipfunc ip_func_ = nullptr;
};

// Exact distances use the same zero padding as the raw records.
class RawQuery {
   public:
    RawQuery() = default;

    // `query` has layout.dim floats.
    void reset(const float* query, const Layout& layout, MetricType metric);

    // Squared L2 distance, or 1 - dot under METRIC_IP.
    [[nodiscard]] float distance(const char* record) const;

   private:
    FloatStorage padded_query_;
    size_t padded_dim_ = 0;
    RawType raw_type_ = RawType::Float32;
    MetricType metric_ = METRIC_L2;
    ex_ipfunc uint8_ip_ = nullptr;  // the 8-bit code product, for uint8 records under IP
};

}  // namespace rabitqlib::ivf_ssd::detail
