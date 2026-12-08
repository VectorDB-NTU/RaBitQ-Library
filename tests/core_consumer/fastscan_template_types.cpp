// Type sets of the FastScan query classes, batch encoders and templates that the library
// compiles for fixed types. Built as is and linked into the tests, so every accepted type
// must compile and have a definition in the library; tests/CMakeLists.txt also builds it
// once per rejected case (RABITQ_TYPE_CASE_<name>), and each of those builds must fail with
// that template's static_assert message.

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include "rabitqlib/core/data_layout.hpp"
#include "rabitqlib/core/metric.hpp"
#include "rabitqlib/fastscan/data_layout.hpp"
#include "rabitqlib/fastscan/detail/lut.hpp"
#include "rabitqlib/fastscan/encoder.hpp"
#include "rabitqlib/fastscan/estimator.hpp"
#include "rabitqlib/fastscan/fastscan.hpp"
#include "rabitqlib/fastscan/pack_codes.hpp"
#include "rabitqlib/fastscan/query.hpp"

using namespace rabitqlib;

namespace {

template <typename T>
void accepted_lut_and_batch_query() {
    T query[64] = {};
    T scratch[64 * 4] = {};
    uint16_t scratch_u16[64 * 4] = {};
    T table[64 * 4] = {};
    T distances[fastscan::kBatchSize] = {};
    const char batch[1] = {};

    Lut<T> lut(query, 64, true);
    Lut<T> copy(lut);
    copy = lut;
    Lut<T> moved(std::move(copy));
    moved = std::move(lut);
    moved.reset(query, 64, scratch, scratch_u16, true);

    BatchQuery<T> batch_query(query, 64);
    BatchQuery<T> batch_copy(batch_query);
    batch_copy = batch_query;
    BatchQuery<T> batch_moved(std::move(batch_copy));
    batch_moved = std::move(batch_query);
    batch_moved.reset(query, 64, scratch);
    batch_moved.set_g_add(T{1});

    fastscan::pack_lut<T>(64, query, table);
    qg_batch_estdist<T>(batch, batch_moved, 64, distances);
    qg_batch_estdist<T, int32_t>(batch, batch_moved, 64, distances);

    std::vector<char> encoded(BatchDataMap<T>::data_bytes(64));
    std::vector<char> qg_encoded(QGBatchDataMap<T>::data_bytes(64));
    T data[64] = {};
    quant::quantize_one_batch<T>(data, data, 1, 64, encoded.data());
    quant::quantize_one_batch<T, false>(data, 1, 64, encoded.data(), METRIC_IP);
    quant::quantize_one_batch<T, true>(data, data, 1, 64, encoded.data());
    quant::quantize_one_batch<T, true>(data, 1, 64, encoded.data());
    quant::quantize_qg_batch<T>(data, data, 1, 64, qg_encoded.data());
    quant::quantize_qg_batch<T>(data, 1, 64, qg_encoded.data(), METRIC_IP);
}

}  // namespace

void accepted_fastscan_template_types() {
    accepted_lut_and_batch_query<float>();
    accepted_lut_and_batch_query<double>();

    float query[64] = {};
    float scratch[64 * 4] = {};
    uint16_t scratch_u16[64 * 4] = {};
    SplitBatchQuery<float> split(query, 64, 3);
    SplitBatchQuery<float> copy(split);
    copy = split;
    SplitBatchQuery<float> moved(std::move(copy));
    moved = std::move(split);
    moved.reset(query, 64, 3, scratch, scratch_u16);
    moved.set_g_add(1.0F, 0.5F);

    std::vector<char> batch(BatchDataMap<float>::data_bytes(64));
    std::vector<char> ex(ExDataMap<float>::data_bytes(64, 3));
    quant::quantize_split_batch(query, query, 1, 64, 3, batch.data(), ex.data());

    uint8_t codes[64 / 8] = {};
    uint8_t blocks[fastscan::kBatchSize * 64 / 8] = {};
    fastscan::pack_codes(64, codes, 1, blocks);
    fastscan::unpack_codes(64, blocks, 1, codes);
}

#if defined(RABITQ_TYPE_CASE_lut)
void rejected() { const Lut<long double> lut; }
#elif defined(RABITQ_TYPE_CASE_batch_query)
void rejected() { const BatchQuery<long double> query; }
#elif defined(RABITQ_TYPE_CASE_split_batch_query)
void rejected() { const SplitBatchQuery<double> query; }
#elif defined(RABITQ_TYPE_CASE_pack_lut)
void rejected() {
    long double query[64] = {};
    long double table[64 * 4] = {};
    fastscan::pack_lut<long double>(64, query, table);
}
#elif defined(RABITQ_TYPE_CASE_qg_batch_estdist)
void rejected() {
    const char batch[1] = {};
    const BatchQuery<float> query;
    float distances[fastscan::kBatchSize] = {};
    qg_batch_estdist<float, int64_t>(batch, query, 64, distances);
}
#elif defined(RABITQ_TYPE_CASE_quantize_one_batch)
void rejected() {
    long double data[64] = {};
    char batch[1024] = {};
    quant::quantize_one_batch<long double, true>(data, data, 1, 64, batch);
}
#elif defined(RABITQ_TYPE_CASE_quantize_one_batch_centroid_free)
void rejected() {
    long double data[64] = {};
    char batch[1024] = {};
    quant::quantize_one_batch<long double>(data, 1, 64, batch);
}
#elif defined(RABITQ_TYPE_CASE_quantize_qg_batch)
void rejected() {
    long double data[64] = {};
    char batch[1024] = {};
    quant::quantize_qg_batch<long double>(data, data, 1, 64, batch);
}
#elif defined(RABITQ_TYPE_CASE_quantize_qg_batch_centroid_free)
void rejected() {
    long double data[64] = {};
    char batch[1024] = {};
    quant::quantize_qg_batch<long double>(data, 1, 64, batch);
}
#endif
