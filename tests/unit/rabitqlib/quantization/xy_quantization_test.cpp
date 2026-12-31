#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "rabitqlib/core/data_layout.hpp"
#include "rabitqlib/core/detail/rabitq_impl.hpp"
#include "rabitqlib/core/encoder.hpp"
#include "rabitqlib/core/estimator.hpp"
#include "rabitqlib/core/metric.hpp"
#include "rabitqlib/core/query.hpp"
#include "rabitqlib/utils/space.hpp"

using namespace rabitqlib;

namespace {

std::vector<float> random_vec(size_t dim, std::mt19937& gen) {
    std::normal_distribution<float> dist(0.0F, 1.0F);
    std::vector<float> v(dim);
    for (auto& x : v) {
        x = dist(gen);
    }
    return v;
}

// A one-hot query makes the ex-code inner product return exactly code[j].
// This checks how scoring interprets the packed codes independently of the
// library's unpacker, rather than only round-tripping through paired code paths.
std::vector<uint8_t> unpack_via_ip_kernel(const uint8_t* packed, size_t dim, size_t bits) {
    std::vector<uint8_t> out(dim, 0);
    if (bits == 0) {
        return out;
    }
    auto ip = select_excode_ipfunc(bits);
    std::vector<float> probe(dim, 0.0F);
    for (size_t j = 0; j < dim; ++j) {
        probe[j] = 1.0F;
        out[j] = static_cast<uint8_t>(std::lround(ip(probe.data(), packed, dim)));
        probe[j] = 0.0F;
    }
    return out;
}

// Convenience wrapper: split_code_with_factor with both factor triplets.
struct XySplitResult {
    std::vector<uint8_t> base_code;
    std::vector<uint8_t> extra_code;
    float f_add_base = 0;
    float f_rescale_base = 0;
    float f_error_base = 0;
    float f_add_full = 0;
    float f_rescale_full = 0;
};

XySplitResult split_code(
    const std::vector<float>& data,
    const std::vector<float>& centroid,
    size_t dim,
    size_t base_bits,
    size_t ex_bits,
    MetricType metric = METRIC_L2
) {
    XySplitResult res;
    res.base_code.resize(dim);
    res.extra_code.resize(dim);

    std::vector<char> base_block(BaseDataMap<float>::data_bytes(dim, base_bits), 0);
    std::vector<char> extra_block(
        ex_bits > 0 ? ExDataMap<float>::data_bytes(dim, ex_bits) : 1, 0
    );

    // The public entry point in core/encoder.hpp maps the raw buffers onto
    // BaseDataMap/ExDataMap.
    quant::quantize_xy_single(
        data.data(),
        centroid.data(),
        dim,
        base_bits,
        ex_bits,
        base_block.data(),
        ex_bits > 0 ? extra_block.data() : nullptr,
        metric
    );

    BaseDataMap<float> base_map(base_block.data(), dim, base_bits);
    res.f_add_base = base_map.f_add();
    res.f_rescale_base = base_map.f_rescale();
    res.f_error_base = base_map.f_error();
    res.base_code = unpack_via_ip_kernel(base_map.base_code(), dim, base_bits);

    if (ex_bits > 0) {
        ExDataMap<float> extra_map(extra_block.data(), dim, ex_bits);
        res.f_add_full = extra_map.f_add_ex();
        res.f_rescale_full = extra_map.f_rescale_ex();
        res.extra_code = unpack_via_ip_kernel(extra_map.ex_code(), dim, ex_bits);
    } else {
        res.f_add_full = res.f_add_base;
        res.f_rescale_full = res.f_rescale_base;
    }
    return res;
}

}  // namespace

// Backward-compat anchor: at base_bits == 1, split_code_with_factor must
// match today's one_bit_code_with_factor + ex_bits_code_with_factor -- codes
// *and* both factor triplets. The base layer's factors are what BinDataMap
// holds in the 1+y path, the full layer's are what ExDataMap holds.
TEST(XyQuantizationTest, BaseBitsOneMatchesExistingOneBitPlusExBits) {
    constexpr size_t kDim = 64;
    constexpr size_t kExBits = 3;

    std::mt19937 gen(42);
    std::vector<float> data = random_vec(kDim, gen);
    std::vector<float> centroid(kDim, 0.0F);

    // Reference: today's separate one_bit_code_with_factor (sign bit + the
    // 1-bit factors) + ex_bits_code_with_factor (magnitude + full factors).
    std::vector<int> ref_binary_code(kDim);
    float ref_f_add_bin = 0;
    float ref_f_rescale_bin = 0;
    float ref_f_error_bin = 0;
    quant::rabitq_impl::one_bit::one_bit_code_with_factor(
        data.data(),
        centroid.data(),
        kDim,
        ref_binary_code.data(),
        ref_f_add_bin,
        ref_f_rescale_bin,
        ref_f_error_bin,
        METRIC_L2
    );

    std::vector<uint8_t> ref_ex_code(kDim);
    float ref_f_add = 0;
    float ref_f_rescale = 0;
    float ref_f_error = 0;
    quant::rabitq_impl::ex_bits::ex_bits_code_with_factor<float, uint8_t>(
        data.data(),
        centroid.data(),
        kDim,
        kExBits,
        ref_ex_code.data(),
        ref_f_add,
        ref_f_rescale,
        ref_f_error,
        METRIC_L2
    );

    // New path: base_bits=1, ex_bits=kExBits.
    XySplitResult res = split_code(data, centroid, kDim, /*base_bits=*/1, kExBits);

    for (size_t i = 0; i < kDim; ++i) {
        EXPECT_EQ(res.base_code[i], static_cast<uint8_t>(ref_binary_code[i]))
            << "dim " << i;
        EXPECT_EQ(res.extra_code[i], ref_ex_code[i]) << "dim " << i;
    }

    EXPECT_NEAR(res.f_add_base, ref_f_add_bin, 1e-4F);
    EXPECT_NEAR(res.f_rescale_base, ref_f_rescale_bin, 1e-4F);
    EXPECT_NEAR(res.f_error_base, ref_f_error_bin, 1e-4F);

    EXPECT_NEAR(res.f_add_full, ref_f_add, 1e-4F);
    EXPECT_NEAR(res.f_rescale_full, ref_f_rescale, 1e-4F);
    // The combined code's f_error is not exposed by the function, so it is not
    // asserted here; ref_f_error stays as documentation of the reference value.
}

// ip(base)*2^ex_bits + ip(extra) must equal ip(total_code) -- the
// linearity the boosting step relies on.
// The sign bit must be assigned the same way here as in the 1-bit path,
// including for an exactly-zero residual component. one_bit_code_with_factor() uses
// `residual > 0`, so a zero lands on the 0 side; combined_code() has to agree
// or the same vector gets different sign bits from the two paths.
//
// Random gaussian data never produces an exact zero, so the other tests here
// cannot catch a divergence -- this one constructs the case directly, by
// putting the centroid exactly on the data value in half the dimensions.
TEST(XyQuantizationTest, SignBitMatchesOneBitPathOnZeroResiduals) {
    constexpr size_t kDim = 64;
    constexpr size_t kExBits = 3;

    std::vector<float> centroid(kDim, 1.0F);
    std::vector<float> data(kDim);
    size_t zero_dims = 0;
    for (size_t j = 0; j < kDim; ++j) {
        if (j % 2 == 0) {
            data[j] = 1.0F;  // exact zero residual
            ++zero_dims;
        } else {
            data[j] = 1.0F + ((static_cast<float>(j % 3) - 1.0F) * 0.7F);
        }
    }
    ASSERT_GT(zero_dims, 0U);

    std::vector<int> ref_bin(kDim, -1);
    float ref_add = 0;
    float ref_rescale = 0;
    float ref_error = 0;
    quant::rabitq_impl::one_bit::one_bit_code_with_factor(
        data.data(), centroid.data(), kDim, ref_bin.data(), ref_add, ref_rescale, ref_error
    );

    std::vector<float> residual(kDim);
    for (size_t j = 0; j < kDim; ++j) {
        residual[j] = data[j] - centroid[j];
    }

    std::vector<int> total_code(kDim, -1);
    quant::rabitq_impl::total_bits::combined_code<float, int>(
        residual.data(), kDim, 1 + kExBits, total_code.data()
    );

    for (size_t j = 0; j < kDim; ++j) {
        EXPECT_EQ(total_code[j] >> kExBits, ref_bin[j]) << "dim " << j;
    }
}

// A residual whose squared norm is zero takes the zero-residual path of the other
// encoders; the split code must reassemble to the same full code. The second case
// has nonzero components whose float squares underflow to zero.
TEST(XyQuantizationTest, ZeroNormResidualMatchesFullCode) {
    constexpr size_t kDim = 64;
    constexpr size_t kExBits = 3;

    std::vector<float> data(kDim, 1.0F);
    std::vector<float> tiny(kDim, 0.0F);
    for (size_t j = 0; j < kDim; j += 2) {
        tiny[j] = 1e-30F;
    }
    ASSERT_EQ(l2norm_sqr<float>(tiny.data(), kDim), 0.0F);
    const std::vector<std::pair<std::vector<float>, std::vector<float>>> cases{
        {data, data}, {tiny, std::vector<float>(kDim, 0.0F)}};

    for (const auto& [input, centroid] : cases) {
        for (size_t base_bits : {1U, 2U}) {
            for (MetricType metric : {METRIC_L2, METRIC_IP}) {
                SCOPED_TRACE(base_bits);
                SCOPED_TRACE(metric);
                XySplitResult res =
                    split_code(input, centroid, kDim, base_bits, kExBits, metric);

                std::vector<uint16_t> full_code(kDim);
                float full_add = 0, full_rescale = 0, full_error = 0;
                quant::quantize_full_single(
                    input.data(),
                    centroid.data(),
                    kDim,
                    base_bits + kExBits,
                    full_code.data(),
                    full_add,
                    full_rescale,
                    full_error,
                    metric
                );
                for (size_t j = 0; j < kDim; ++j) {
                    const uint32_t total =
                        (static_cast<uint32_t>(res.base_code[j]) << kExBits) |
                        static_cast<uint32_t>(res.extra_code[j]);
                    EXPECT_EQ(total, full_code[j]) << "dim " << j;
                }
                EXPECT_EQ(res.f_rescale_full, 0.0F);
            }
        }
    }
}

TEST(XyQuantizationTest, BaseBitsOneMatchesExistingFactorsOnZeroResidualComponents) {
    constexpr size_t kDim = 64;
    constexpr size_t kExBits = 3;

    std::vector<float> centroid(kDim, 1.0F);
    std::vector<float> data(kDim);
    for (size_t dim = 0; dim < kDim; ++dim) {
        data[dim] = dim % 2 == 0
                        ? centroid[dim]
                        : centroid[dim] +
                              ((static_cast<float>(static_cast<int>(dim % 3) - 1)) * 0.7F);
    }

    for (MetricType metric : {METRIC_L2, METRIC_IP}) {
        std::vector<int> reference_base_code(kDim);
        float reference_base_add = 0;
        float reference_base_rescale = 0;
        float reference_base_error = 0;
        quant::rabitq_impl::one_bit::one_bit_code_with_factor(
            data.data(),
            centroid.data(),
            kDim,
            reference_base_code.data(),
            reference_base_add,
            reference_base_rescale,
            reference_base_error,
            metric
        );

        std::vector<uint8_t> reference_extra_code(kDim);
        float reference_full_add = 0;
        float reference_full_rescale = 0;
        float reference_full_error = 0;
        quant::rabitq_impl::ex_bits::ex_bits_code_with_factor<float, uint8_t>(
            data.data(),
            centroid.data(),
            kDim,
            kExBits,
            reference_extra_code.data(),
            reference_full_add,
            reference_full_rescale,
            reference_full_error,
            metric
        );

        XySplitResult result =
            split_code(data, centroid, kDim, /*base_bits=*/1, kExBits, metric);

        for (size_t dim = 0; dim < kDim; ++dim) {
            EXPECT_EQ(result.base_code[dim], reference_base_code[dim]);
            EXPECT_EQ(result.extra_code[dim], reference_extra_code[dim]);
        }
        EXPECT_NEAR(result.f_add_base, reference_base_add, 1e-4F);
        EXPECT_NEAR(result.f_rescale_base, reference_base_rescale, 1e-4F);
        EXPECT_NEAR(result.f_error_base, reference_base_error, 1e-4F);
        EXPECT_NEAR(result.f_add_full, reference_full_add, 1e-4F);
        EXPECT_NEAR(result.f_rescale_full, reference_full_rescale, 1e-4F);
    }
}

// A point sitting exactly on its centroid is normal (an IVF cluster of one,
// or a duplicate of the centroid). code_factors must return the same finite
// zeros one_bit_code_with_factor and ex_bits_code_with_factor return, not a
// NaN f_error -- a NaN propagates into low_dist and makes every pruning
// comparison false, so such a node is never pruned.
//
// Goes through quantize_xy_single rather than code_factors directly: the
// combined_code-level test above cannot reach this, which is how it was
// missed.
TEST(XyQuantizationTest, ZeroResidualGivesFiniteFactors) {
    constexpr size_t kDim = 64;
    std::vector<float> centroid(kDim, 0.7F);
    std::vector<float> data = centroid;  // residual is exactly zero

    for (size_t base_bits : {1U, 2U, 4U, 8U}) {
        for (size_t ex_bits : {0U, 1U, 3U}) {
            if (base_bits + ex_bits > quant::rabitq_impl::xy_bits::kMaxCombinedBits) {
                continue;
            }
            std::vector<char> base_block(
                BaseDataMap<float>::data_bytes(kDim, base_bits), 0
            );
            std::vector<char> ex_block(
                ex_bits > 0 ? ExDataMap<float>::data_bytes(kDim, ex_bits) : 1, 0
            );
            quant::quantize_xy_single(
                data.data(),
                centroid.data(),
                kDim,
                base_bits,
                ex_bits,
                base_block.data(),
                ex_bits > 0 ? ex_block.data() : nullptr,
                METRIC_L2
            );

            ConstBaseDataMap<float> base_map(base_block.data(), kDim, base_bits);
            EXPECT_TRUE(std::isfinite(base_map.f_add())) << base_bits << "+" << ex_bits;
            EXPECT_TRUE(std::isfinite(base_map.f_rescale())) << base_bits << "+" << ex_bits;
            EXPECT_TRUE(std::isfinite(base_map.f_error())) << base_bits << "+" << ex_bits;
            EXPECT_FLOAT_EQ(base_map.f_error(), 0.0F) << base_bits << "+" << ex_bits;

            if (ex_bits > 0) {
                ConstExDataMap<float> ex_map(ex_block.data(), kDim, ex_bits);
                EXPECT_TRUE(std::isfinite(ex_map.f_add_ex()))
                    << base_bits << "+" << ex_bits;
                EXPECT_TRUE(std::isfinite(ex_map.f_rescale_ex()))
                    << base_bits << "+" << ex_bits;
            }
        }
    }
}

TEST(XyQuantizationTest, CollinearResidualGivesFiniteErrorFactor) {
    constexpr size_t kDim = 64;
    constexpr size_t kBaseBits = 2;

    std::mt19937 gen(314);
    std::uniform_real_distribution<float> scale_dist(0.001F, 10000.0F);
    std::uniform_int_distribution<int> code_dist(0, 3);

    const float scale = scale_dist(gen);
    std::vector<float> centroid(kDim, 0.0F);
    std::vector<float> data(kDim);
    for (float& value : data) {
        value = (static_cast<float>(code_dist(gen)) - 1.5F) * scale;
    }

    std::vector<char> base_data(BaseDataMap<float>::data_bytes(kDim, kBaseBits), 0);
    quant::quantize_xy_single(
        data.data(),
        centroid.data(),
        kDim,
        kBaseBits,
        /*ex_bits=*/0,
        base_data.data(),
        /*ex_data=*/nullptr,
        METRIC_L2
    );

    ConstBaseDataMap<float> base_map(base_data.data(), kDim, kBaseBits);
    EXPECT_TRUE(std::isfinite(base_map.f_add()));
    EXPECT_TRUE(std::isfinite(base_map.f_rescale()));
    EXPECT_TRUE(std::isfinite(base_map.f_error()));
    EXPECT_FLOAT_EQ(base_map.f_error(), 0.0F);
}

// The base code must be stored exactly once: total storage is
// (base_bits + ex_bits) bits per dimension plus 5 floats (3 base factors +
// 2 full factors), never (2*base_bits + ex_bits) as an independently
// quantized second layer would cost.
TEST(XyQuantizationTest, StorageCostsBasePlusExtraBitsOnly) {
    constexpr size_t kDim = 128;
    constexpr size_t kBaseBits = 3;
    constexpr size_t kExBits = 4;

    size_t base_bytes = BaseDataMap<float>::data_bytes(kDim, kBaseBits);
    size_t extra_bytes = ExDataMap<float>::data_bytes(kDim, kExBits);

    EXPECT_EQ(base_bytes + extra_bytes, (kDim * (kBaseBits + kExBits) / 8) + (5 * 4));
    EXPECT_EQ(ExDataMap<float>::data_bytes(kDim, 0), 0U);
}

// End-to-end backward-compat check: at base_bits=1, quantize_xy_single +
// xy_single_base_dist + split_distance_boosting must agree with today's production
// formula ((1<<ex_bits)*ip_x0_qr + ip_func_(ex_code) + g_kbxsumq), using a
// plain reference dot product in place of the popcount kernel for ip_x0_qr.
// xy_single_full_dist must land on the same estimate and, like
// split_single_fulldist_direct, bound it with f_error_base / 2^ex_bits.
TEST(XyQuantizationTest, EndToEndMatchesExistingFormulaAtBaseBitsOne) {
    constexpr size_t kDim = 128;
    constexpr size_t kExBits = 5;

    std::mt19937 gen(123);
    std::vector<float> data = random_vec(kDim, gen);
    std::vector<float> centroid = random_vec(kDim, gen);
    std::vector<float> query = random_vec(kDim, gen);

    constexpr float kGAdd = 3.5F;
    constexpr float kGError = 0.75F;

    // --- Reference: today's production formula, built from the existing,
    // unchanged one_bit_code_with_factor + ex_bits_code_with_factor. ---
    std::vector<int> ref_binary_code(kDim);
    float ref_f_add_bin = 0;
    float ref_f_rescale_bin = 0;
    float ref_f_error_bin = 0;
    quant::rabitq_impl::one_bit::one_bit_code_with_factor(
        data.data(),
        centroid.data(),
        kDim,
        ref_binary_code.data(),
        ref_f_add_bin,
        ref_f_rescale_bin,
        ref_f_error_bin,
        METRIC_L2
    );

    std::vector<uint8_t> ref_ex_code(kDim);
    float ref_f_add_ex = 0;
    float ref_f_rescale_ex = 0;
    float ref_f_error_ex = 0;
    quant::rabitq_impl::ex_bits::ex_bits_code_with_factor<float, uint8_t>(
        data.data(),
        centroid.data(),
        kDim,
        kExBits,
        ref_ex_code.data(),
        ref_f_add_ex,
        ref_f_rescale_ex,
        ref_f_error_ex,
        METRIC_L2
    );

    double ip_x0_qr = 0;
    double ex_ip = 0;
    double sumq = 0;
    for (size_t i = 0; i < kDim; ++i) {
        ip_x0_qr += static_cast<double>(query[i]) * static_cast<double>(ref_binary_code[i]);
        ex_ip += static_cast<double>(query[i]) * static_cast<double>(ref_ex_code[i]);
        sumq += query[i];
    }
    double ref_c_b = -(static_cast<double>(1 << (kExBits + 1)) - 1) / 2.0;
    double ref_kbxsumq = sumq * ref_c_b;

    // 1-bit stage, as split_single_estdist_direct computes it.
    float ref_base_est = static_cast<float>(
        ref_f_add_bin + kGAdd + (ref_f_rescale_bin * (ip_x0_qr - (0.5 * sumq)))
    );

    // Boosted stage, as split_distance_boosting computes it.
    float ref_full_est = static_cast<float>(
        ref_f_add_ex + kGAdd +
        (ref_f_rescale_ex *
         (static_cast<double>(1 << kExBits) * ip_x0_qr + ex_ip + ref_kbxsumq))
    );

    // --- New path ---
    std::vector<char> base_data(BaseDataMap<float>::data_bytes(kDim, 1));
    std::vector<char> extra_data(ExDataMap<float>::data_bytes(kDim, kExBits));
    quant::quantize_xy_single(
        data.data(),
        centroid.data(),
        kDim,
        /*base_bits=*/1,
        kExBits,
        base_data.data(),
        extra_data.data()
    );

    SplitSingleQuery<float> q_obj(
        query.data(), kDim, kExBits, quant::RabitqConfig(), METRIC_L2, /*base_bits=*/1
    );

    auto base_ip_func = select_excode_ipfunc(1);
    auto extra_ip_func = select_excode_ipfunc(kExBits);

    float ip_base = 0;
    float base_est = 0;
    float base_low = 0;
    xy_single_base_dist(
        base_data.data(),
        base_ip_func,
        q_obj,
        kDim,
        /*base_bits=*/1,
        ip_base,
        base_est,
        base_low,
        kGAdd,
        kGError
    );

    EXPECT_NEAR(ip_base, static_cast<float>(ip_x0_qr), 1e-3F);
    EXPECT_NEAR(base_est, ref_base_est, 1e-2F);
    EXPECT_NEAR(base_low, base_est - (ref_f_error_bin * kGError), 1e-4F);

    // split_distance_boosting reads g_add off the query rather than taking
    // it as a parameter; there is no x+y-specific boosting function.
    q_obj.set_g_add(std::sqrt(kGAdd));
    float boosted_est = split_distance_boosting(
        extra_data.data(), extra_ip_func, q_obj, kDim, kExBits, ip_base
    );

    EXPECT_NEAR(boosted_est, ref_full_est, 1e-2F);

    // The one-shot path recomputes ip_base itself and must agree exactly with
    // the boosted path, plus supply the lower bound boosting omits.
    float full_est = 0;
    float full_low = 0;
    float full_ip_base = 0;
    xy_single_full_dist(
        base_data.data(),
        extra_data.data(),
        base_ip_func,
        extra_ip_func,
        q_obj,
        kDim,
        /*base_bits=*/1,
        kExBits,
        full_est,
        full_low,
        full_ip_base,
        kGAdd,
        kGError
    );

    EXPECT_FLOAT_EQ(full_ip_base, ip_base);
    EXPECT_FLOAT_EQ(full_est, boosted_est);
    EXPECT_NEAR(
        full_low,
        full_est - (ref_f_error_bin * kGError / static_cast<float>(1 << kExBits)),
        1e-4F
    );
}

// The boosted estimate must equal the estimate you would get by reading the
// whole (base_bits+ex_bits)-bit code directly -- i.e. reusing the filter
// stage's base inner product loses nothing. This is the property the old
// two-layer implementation could not have, since its two layers held
// different codes.
TEST(XyQuantizationTest, BoostedEstimateMatchesUnsplitCombinedCode) {
    constexpr size_t kDim = 128;
    constexpr size_t kBaseBits = 3;
    constexpr size_t kExBits = 4;

    std::mt19937 gen(2024);
    std::vector<float> data = random_vec(kDim, gen);
    std::vector<float> centroid = random_vec(kDim, gen);
    std::vector<float> query = random_vec(kDim, gen);

    // g_add / g_error as the L2 search path actually supplies them
    // (||q - centroid||^2 and ||q - centroid||), so the filter's lower bound
    // below is the real one rather than an arbitrary scaling of f_error.
    float q_to_cent_sqr = 0;
    for (size_t i = 0; i < kDim; ++i) {
        float d = query[i] - centroid[i];
        q_to_cent_sqr += d * d;
    }
    const float g_error = std::sqrt(q_to_cent_sqr);
    const float g_add = q_to_cent_sqr;

    XySplitResult res = split_code(data, centroid, kDim, kBaseBits, kExBits);

    // Encode the unsplit reference independently of XY splitting and packed reads.
    std::vector<uint16_t> full_code(kDim);
    float full_add = 0, full_rescale = 0, full_error = 0;
    quant::quantize_full_single(
        data.data(),
        centroid.data(),
        kDim,
        kBaseBits + kExBits,
        full_code.data(),
        full_add,
        full_rescale,
        full_error
    );

    double total_ip = 0;
    double sumq = 0;
    for (size_t i = 0; i < kDim; ++i) {
        uint32_t total = (static_cast<uint32_t>(res.base_code[i]) << kExBits) |
                         static_cast<uint32_t>(res.extra_code[i]);
        EXPECT_EQ(total, full_code[i]) << "dim " << i;
        total_ip += static_cast<double>(query[i]) * full_code[i];
        sumq += query[i];
    }
    double c_b = -(static_cast<double>(1 << (kBaseBits + kExBits)) - 1) / 2.0;
    float ref_est =
        static_cast<float>(full_add + g_add + (full_rescale * (total_ip + (sumq * c_b))));

    std::vector<char> base_data(BaseDataMap<float>::data_bytes(kDim, kBaseBits));
    std::vector<char> extra_data(ExDataMap<float>::data_bytes(kDim, kExBits));
    quant::quantize_xy_single(
        data.data(),
        centroid.data(),
        kDim,
        kBaseBits,
        kExBits,
        base_data.data(),
        extra_data.data()
    );

    SplitSingleQuery<float> q_obj(
        query.data(), kDim, kExBits, quant::RabitqConfig(), METRIC_L2, kBaseBits
    );

    float ip_base = 0;
    float base_est = 0;
    float base_low = 0;
    xy_single_base_dist(
        base_data.data(),
        select_excode_ipfunc(kBaseBits),
        q_obj,
        kDim,
        kBaseBits,
        ip_base,
        base_est,
        base_low,
        g_add,
        g_error
    );

    q_obj.set_g_add(std::sqrt(g_add));
    float full_est = split_distance_boosting(
        extra_data.data(), select_excode_ipfunc(kExBits), q_obj, kDim, kExBits, ip_base
    );

    EXPECT_NEAR(full_est, ref_est, 1e-2F);
    // The cheap filter's lower bound must not exclude the refined estimate,
    // otherwise the base layer would prune candidates the refine layer would
    // have kept.
    EXPECT_LE(base_low, full_est);
}

TEST(XyQuantizationTest, CombinedBitsBeyondCapThrows) {
    constexpr size_t kDim = 64;
    std::mt19937 gen(1);
    std::vector<float> data = random_vec(kDim, gen);
    std::vector<float> centroid(kDim, 0.0F);

    auto call_with_bad_bits = [&]() {
        split_code(data, centroid, kDim, /*base_bits=*/8, /*ex_bits=*/8);
    };
    EXPECT_THROW(call_with_bad_bits(), std::invalid_argument);
}

// Copies and moves carry the codes, the borrowed query, every correction and the
// metric that set_g_add uses.
TEST(XyQuantizationTest, SplitSingleQueryCopiesAndMovesAllState) {
    constexpr size_t kDim = 64;
    constexpr size_t kWords = (kDim + 63) / 64 * SplitSingleQuery<float>::kNumBits;
    std::mt19937 gen(3);
    std::vector<float> query = random_vec(kDim, gen);
    std::vector<float> other_query = random_vec(kDim, gen);
    SplitSingleQuery<float> source(
        query.data(), kDim, 3, quant::RabitqConfig(), METRIC_IP, /*base_bits=*/2
    );
    source.set_g_add(1.5F, 0.25F);
    const auto expect_same = [&](const SplitSingleQuery<float>& prepared) {
        EXPECT_EQ(prepared.rotated_query(), source.rotated_query());
        EXPECT_TRUE(
            std::equal(
                prepared.query_bin(), prepared.query_bin() + kWords, source.query_bin()
            )
        );
        EXPECT_EQ(prepared.delta(), source.delta());
        EXPECT_EQ(prepared.vl(), source.vl());
        EXPECT_EQ(prepared.g_k1xsumq(), source.g_k1xsumq());
        EXPECT_EQ(prepared.g_kbase_sumq(), source.g_kbase_sumq());
        EXPECT_EQ(prepared.g_kbxsumq(), source.g_kbxsumq());
        EXPECT_EQ(prepared.g_add(), source.g_add());
        EXPECT_EQ(prepared.g_error(), source.g_error());
    };

    // The targets start as L2 queries of another vector with base_bits 1.
    SplitSingleQuery<float> copied(other_query.data(), kDim, 0, quant::RabitqConfig());
    ASSERT_NE(copied.delta(), source.delta());
    ASSERT_NE(copied.g_kbase_sumq(), source.g_kbase_sumq());
    copied = source;
    expect_same(copied);
    copied.set_g_add(2.0F, 0.75F);  // IP: g_add is -query_centroid_ip
    EXPECT_EQ(copied.g_add(), -0.75F);
    EXPECT_EQ(copied.g_error(), 2.0F);

    SplitSingleQuery<float> move_assigned(
        other_query.data(), kDim, 0, quant::RabitqConfig()
    );
    SplitSingleQuery<float> temporary(source);
    expect_same(temporary);
    move_assigned = std::move(temporary);
    expect_same(move_assigned);
    SplitSingleQuery<float> moved_from(source);
    SplitSingleQuery<float> move_constructed(std::move(moved_from));
    expect_same(move_constructed);
    for (auto* moved : {&move_assigned, &move_constructed}) {
        moved->set_g_add(2.0F, 0.75F);  // the metric moved too: IP
        EXPECT_EQ(moved->g_add(), -0.75F);
    }
}

TEST(XyQuantizationTest, SplitSingleQueryRejectsInvalidBitWidths) {
    constexpr size_t kDim = 64;
    std::vector<float> query(kDim, 1.0F);

    for (const auto& [base_bits, ex_bits] :
         {std::pair<size_t, size_t>{0, 0}, {9, 0}, {1, 9}, {8, 2}, {32, 0}}) {
        EXPECT_THROW(
            SplitSingleQuery<float>(
                query.data(), kDim, ex_bits, quant::RabitqConfig(), METRIC_L2, base_bits
            ),
            std::invalid_argument
        ) << "base_bits="
          << base_bits << ", ex_bits=" << ex_bits;
    }
}

// Both layers are packed, so a dimension such as 784 is rejected whatever their widths.
TEST(XyQuantizationTest, EncoderRequiresAMultipleOf32BeforeWriting) {
    const std::vector<float> data(1024, 0.5F), centroid(1024, 0.25F);
    const std::vector<double> data_f64(1024, 0.5), centroid_f64(1024, 0.25);
    const auto expect_rejected = [](const auto& call) {
        try {
            call();
            ADD_FAILURE() << "Expected std::invalid_argument";
        } catch (const std::invalid_argument& error) {
            EXPECT_EQ(
                std::string(error.what()),
                "Packed base and extra-bit codes require padded_dim to be a positive "
                "multiple of 32"
            );
        }
    };
    for (size_t dim : {0U, 16U, 100U, 784U}) {
        for (size_t base_bits = 1; base_bits <= 8; ++base_bits) {
            for (size_t ex_bits = 0; base_bits + ex_bits <= 9; ++ex_bits) {
                SCOPED_TRACE(
                    ::testing::Message()
                    << "dim " << dim << " base " << base_bits << " extra " << ex_bits
                );
                std::vector<char> base(1024, 0x5A), extra(1024, 0x5A);
                const auto untouched = base;
                expect_rejected([&] {
                    quant::quantize_xy_single(
                        data.data(),
                        centroid.data(),
                        dim,
                        base_bits,
                        ex_bits,
                        base.data(),
                        extra.data()
                    );
                });
                expect_rejected([&] {
                    quant::rabitq_impl::xy_bits::split_code_with_factor(
                        data_f64.data(),
                        centroid_f64.data(),
                        dim,
                        base_bits,
                        ex_bits,
                        base.data(),
                        extra.data()
                    );
                });
                EXPECT_EQ(base, untouched);
                EXPECT_EQ(extra, untouched);
            }
        }
    }
}

// Accepted dimensions with a final 32-coordinate tail: the two layers hold the high and
// low bits of the combined code, and the factors survive the packing that follows them.
TEST(XyQuantizationTest, EncoderAcceptsMultiplesOf32) {
    std::mt19937 gen(7);
    for (size_t dim : {32U, 96U, 800U}) {
        const auto data = random_vec(dim, gen);
        const auto centroid = random_vec(dim, gen);
        std::vector<float> residual(dim);
        for (size_t i = 0; i < dim; ++i) {
            residual[i] = data[i] - centroid[i];
        }
        for (size_t base_bits = 1; base_bits <= 8; ++base_bits) {
            for (size_t ex_bits = 0; base_bits + ex_bits <= 9; ++ex_bits) {
                SCOPED_TRACE(
                    ::testing::Message()
                    << "dim " << dim << " base " << base_bits << " extra " << ex_bits
                );
                std::vector<int> total(dim);
                quant::rabitq_impl::total_bits::combined_code<float, int>(
                    residual.data(), dim, base_bits + ex_bits, total.data()
                );
                std::vector<int> high(dim);
                for (size_t i = 0; i < dim; ++i) {
                    high[i] = total[i] >> ex_bits;
                }
                const auto factors = [&](const std::vector<int>& code, size_t bits) {
                    std::array<float, 3> out{};
                    quant::rabitq_impl::xy_bits::code_factors<float>(
                        residual.data(),
                        centroid.data(),
                        dim,
                        code.data(),
                        -(static_cast<float>((1U << bits) - 1) / 2.0F),
                        out[0],
                        out[1],
                        out[2],
                        METRIC_L2
                    );
                    return out;
                };
                const auto stored = split_code(data, centroid, dim, base_bits, ex_bits);
                for (size_t i = 0; i < dim; ++i) {
                    ASSERT_EQ(stored.base_code[i], high[i]) << i;
                    ASSERT_EQ(stored.extra_code[i], total[i] & ((1 << ex_bits) - 1)) << i;
                }
                const auto base = factors(high, base_bits);
                EXPECT_EQ(stored.f_add_base, base[0]);
                EXPECT_EQ(stored.f_rescale_base, base[1]);
                EXPECT_EQ(stored.f_error_base, base[2]);
                const auto full = factors(total, base_bits + ex_bits);
                EXPECT_EQ(stored.f_add_full, full[0]);
                EXPECT_EQ(stored.f_rescale_full, full[1]);
            }
        }
    }
}
