#include <arm_neon.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>

#include "quantization_dispatch.hpp"
#include "rabitqlib/utils/bitops.hpp"
#include "rescale_search.hpp"

namespace rabitqlib::simd::detail {
namespace {

// NEON port of evaluate_scale_state_avx2. Two float64x2 registers form the same
// four lanes as one __m256d: lane k accumulates coordinates i with i % 4 == k.
// Keeping that lane layout and the per-lane strict comparisons gives the same
// partial sums and boundary indices as the AVX2 evaluator, and therefore the
// same interval search and the same fallback decisions.
//
// For a_i = magnitudes[i], c_i = min(floor(scale*a_i), max_code), q_i = c_i+0.5,
// return N = sum(a_i*q_i), S = sum(q_i*q_i), and the constant-code interval
// [first, next). See quantization_avx2.cpp for the rounding argument.
struct Lanes {
    float64x2_t lo;
    float64x2_t hi;
};

inline Lanes splat(double value) { return {vdupq_n_f64(value), vdupq_n_f64(value)}; }

// Bit k of the result is set when lane k of the mask is all ones.
inline unsigned movemask(uint64x2_t lo, uint64x2_t hi) {
    return static_cast<unsigned>(vgetq_lane_u64(lo, 0) & 1U) |
           static_cast<unsigned>(vgetq_lane_u64(lo, 1) & 1U) << 1U |
           static_cast<unsigned>(vgetq_lane_u64(hi, 0) & 1U) << 2U |
           static_cast<unsigned>(vgetq_lane_u64(hi, 1) & 1U) << 3U;
}

RescaleSearchState evaluate_scale_state_neon(
    const double* magnitudes,
    const double* reciprocals,
    size_t dim,
    int max_code,
    double t_start,
    double t_end,
    double scale
) {
    const float64x2_t z = vdupq_n_f64(0);
    const float64x2_t one = vdupq_n_f64(1);
    const float64x2_t half = vdupq_n_f64(0.5);
    const float64x2_t vt = vdupq_n_f64(scale);
    const float64x2_t vcap = vdupq_n_f64(max_code);
    const float64x2_t inf = vdupq_n_f64(std::numeric_limits<double>::infinity());
    const float64x2_t guard =
        vdupq_n_f64(2 * std::numeric_limits<double>::epsilon() * (max_code + 1.0));
    const float64x2_t four = vdupq_n_f64(4);

    Lanes vn = splat(0), vd = splat(0), vfirst = splat(0);
    Lanes vnext = splat(std::numeric_limits<double>::infinity());
    Lanes positions = {
        vcombine_f64(vdup_n_f64(0), vdup_n_f64(1)),
        vcombine_f64(vdup_n_f64(2), vdup_n_f64(3))};
    Lanes first_idx = splat(-1), next_idx = splat(-1);

    size_t i = 0;
    for (; i + 4 <= dim; i += 4) {
        const float64x2_t v_lo = vld1q_f64(magnitudes + i);
        const float64x2_t v_hi = vld1q_f64(magnitudes + i + 2);
        const float64x2_t r_lo = vld1q_f64(reciprocals + i);
        const float64x2_t r_hi = vld1q_f64(reciprocals + i + 2);
        const float64x2_t p_lo = vmulq_f64(v_lo, vt);
        const float64x2_t p_hi = vmulq_f64(v_hi, vt);
        // vrndmq rounds toward minus infinity, matching _mm256_floor_pd.
        float64x2_t c_lo = vminq_f64(vrndmq_f64(p_lo), vcap);
        float64x2_t c_hi = vminq_f64(vrndmq_f64(p_hi), vcap);

        // Floor is sufficient away from integer boundaries. The guard covers
        // multiplication rounding near those boundaries; saturation removes
        // the upper boundary. Zero magnitudes always keep code zero.
        const auto interior = [&](float64x2_t p, float64x2_t c) {
            return vandq_u64(
                vcgtq_f64(p, vaddq_f64(c, guard)),
                vorrq_u64(
                    vceqq_f64(c, vcap), vcltq_f64(p, vsubq_f64(vaddq_f64(c, one), guard))
                )
            );
        };
        const unsigned boundary = ~movemask(interior(p_lo, c_lo), interior(p_hi, c_hi)) &
                                  movemask(vcgtq_f64(v_lo, z), vcgtq_f64(v_hi, z)) & 15U;
        // Repair only flagged lanes using the heap's division-based thresholds.
        if (boundary != 0) {
            double corrected[4];
            vst1q_f64(corrected, c_lo);
            vst1q_f64(corrected + 2, c_hi);
            for (unsigned mask = boundary; mask != 0; mask &= mask - 1) {
                const unsigned k = bitops::countr_zero32(mask);
                corrected[k] = quantized_level_at_scale(magnitudes[i + k], scale, max_code);
            }
            c_lo = vld1q_f64(corrected);
            c_hi = vld1q_f64(corrected + 2);
        }

        // Lane-local contributions to N/S, accumulated in double. The products
        // are exact in double, so fused and separate multiply-add round alike.
        const float64x2_t q_lo = vaddq_f64(c_lo, half);
        const float64x2_t q_hi = vaddq_f64(c_hi, half);
        vn.lo = vaddq_f64(vn.lo, vmulq_f64(v_lo, q_lo));
        vn.hi = vaddq_f64(vn.hi, vmulq_f64(v_hi, q_hi));
        vd.lo = vaddq_f64(vd.lo, vmulq_f64(q_lo, q_lo));
        vd.hi = vaddq_f64(vd.hi, vmulq_f64(q_hi, q_hi));

        // A coordinate enters its current code at c_i/a_i (only if c_i>0) and
        // leaves at (c_i+1)/a_i (only if a_i>0 and not saturated). Inactive
        // coordinates contribute zero to max(first) and infinity to min(next).
        const auto update = [&](float64x2_t c,
                                float64x2_t v,
                                float64x2_t r,
                                float64x2_t pos,
                                float64x2_t& first,
                                float64x2_t& next,
                                float64x2_t& fidx,
                                float64x2_t& nidx) {
            const uint64x2_t af = vcgtq_f64(c, z);
            const uint64x2_t an = vandq_u64(vcltq_f64(c, vcap), vcgtq_f64(v, z));
            const float64x2_t f = vbslq_f64(af, vmulq_f64(c, r), z);
            const float64x2_t n = vbslq_f64(an, vmulq_f64(vaddq_f64(c, one), r), inf);
            const uint64x2_t fm = vandq_u64(af, vcgtq_f64(f, first));
            const uint64x2_t nm = vandq_u64(an, vcltq_f64(n, next));
            // Keep each lane's original coordinate index with its extremum,
            // so the final boundary can be recomputed by division.
            fidx = vbslq_f64(fm, pos, fidx);
            nidx = vbslq_f64(nm, pos, nidx);
            first = vmaxq_f64(first, f);
            next = vminq_f64(next, n);
        };
        update(
            c_lo, v_lo, r_lo, positions.lo, vfirst.lo, vnext.lo, first_idx.lo, next_idx.lo
        );
        update(
            c_hi, v_hi, r_hi, positions.hi, vfirst.hi, vnext.hi, first_idx.hi, next_idx.hi
        );
        positions.lo = vaddq_f64(positions.lo, four);
        positions.hi = vaddq_f64(positions.hi, four);
    }

    // Reduce in the same lane order as the AVX2 kernel: ((l0 + l1) + l2) + l3.
    double ns[4], ds[4], fs[4], ts[4], fp[4], np[4];
    vst1q_f64(ns, vn.lo);
    vst1q_f64(ns + 2, vn.hi);
    vst1q_f64(ds, vd.lo);
    vst1q_f64(ds + 2, vd.hi);
    vst1q_f64(fs, vfirst.lo);
    vst1q_f64(fs + 2, vfirst.hi);
    vst1q_f64(ts, vnext.lo);
    vst1q_f64(ts + 2, vnext.hi);
    vst1q_f64(fp, first_idx.lo);
    vst1q_f64(fp + 2, first_idx.hi);
    vst1q_f64(np, next_idx.lo);
    vst1q_f64(np + 2, next_idx.hi);
    RescaleSearchState s{
        ns[0] + ns[1] + ns[2] + ns[3], ds[0] + ds[1] + ds[2] + ds[3], t_start, t_end};
    // Index -1 means this lane never had an active boundary candidate.
    size_t fi[4], ni[4];
    for (size_t k = 0; k < 4; ++k) {
        fi[k] = fp[k] < 0 ? std::numeric_limits<size_t>::max() : static_cast<size_t>(fp[k]);
        ni[k] = np[k] < 0 ? std::numeric_limits<size_t>::max() : static_cast<size_t>(np[k]);
    }
    const size_t fk = std::max_element(fs, fs + 4) - fs;
    const size_t nk = std::min_element(ts, ts + 4) - ts;
    // Recover exact boundary events and handle the remaining zero to three coordinates.
    return finish_scale_state(s, magnitudes, fi[fk], ni[nk], i, dim, max_code, scale);
}

}  // namespace
}  // namespace rabitqlib::simd::detail

namespace rabitqlib::simd {
double best_rescale_factor_neon(
    const float* magnitudes, size_t dim, int max_code, double start, double end
) {
    return detail::best_scale_or_fallback(
        magnitudes, dim, max_code, start, end, detail::evaluate_scale_state_neon
    );
}
double best_rescale_factor_with_workspace_neon(
    const float* magnitudes,
    size_t dim,
    int max_code,
    double start,
    double end,
    double* promoted,
    double* reciprocals
) {
    return detail::best_scale_or_fallback(
        magnitudes,
        dim,
        max_code,
        start,
        end,
        detail::evaluate_scale_state_neon,
        promoted,
        reciprocals
    );
}
}  // namespace rabitqlib::simd
