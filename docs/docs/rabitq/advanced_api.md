# Provisional advanced API

The [stable core API v1](core_api.md) is the only frozen C++ interface. Integrations that
store their own record layouts or score 32-vector FastScan batches use advanced core and
FastScan interfaces instead. This page lists the advanced interfaces that real
integrations use, so that they can see what a release changes. The list is taken from the
symbols [zvec](../integrations/zvec.md) calls (zvec main
[`02a48109`](https://github.com/alibaba/zvec/tree/02a48109e3fe1701ff865fdd8b0efb3833baa0a1),
2026-12-14, which uses the same set as `037340f` of 2026-12-09).

These interfaces are **provisional**:

- They are not frozen. A minor release may change or remove them.
- Every release that changes one says so in its release notes, with the replacement. For
  example, 0.8.0 renamed `SplitBatchQuery::kbxsumq()` to `g_kbxsumq()` without an alias.
- Neither source nor binary compatibility is promised beyond those notes. Rebuild against
  each release, as for [v1](core_api.md#compatibility-limits).

## Members

Headers are under `include/rabitqlib/`. Members marked *(tests)* appear only in zvec's
tests.

| Header | Members |
| --- | --- |
| `core/rotator.hpp` | `Rotator<float>`: `rotate`, `load(const char*)`, `save(char*)`, `dump_bytes`; `choose_rotator<float>(dim, type, padded_dim[, seed])`; `rotator_impl::make_rotator_for_loading` *(tests)* |
| `core/types.hpp` | `RotatorType`, whose ordinals (`MatrixRotator` 0, `FhtKacRotator` 1, `FhtBlockRotator` 2) are frozen because integrations store them; `quant::RabitqConfig` |
| `core/metric.hpp` | `MetricType`, `METRIC_L2`, `METRIC_IP` (also part of v1) |
| `core/encoder.hpp` | `quant::faster_config`, `quant::quantize_split_single` |
| `core/query.hpp` | `SplitSingleQuery<float>` constructor and `kNumBits` |
| `core/estimator.hpp` | `split_single_estdist`, `split_single_fulldist`, `split_distance_boosting` |
| `core/data_layout.hpp` | `BinDataMap<float>::data_bytes`; `ExDataMap<float>`: constructor *(tests)*, `data_bytes`, `ex_code` *(tests)* |
| `fastscan/query.hpp` | `SplitBatchQuery<float>`: default constructor, `reset` with caller scratch, `set_g_add`, `lut` *(tests)*, `delta` *(tests)*, `g_add` *(tests)*, `g_error` *(tests)*, `g_kbxsumq` *(tests)*, `rotated_query` *(tests)* |
| `fastscan/estimator.hpp` | `split_batch_estdist`, both forms |
| `fastscan/encoder.hpp` | `quant::quantize_split_batch` |
| `fastscan/data_layout.hpp` | `BatchDataMap<float>::data_bytes` |
| `fastscan/pack_codes.hpp` | `fastscan::kBatchSize` |
| `fastscan/fastscan.hpp` | Included directly; no member of its own is used |
| `utils/space.hpp` | `euclidean_sqr<float>`, `dot_product<float>`, `select_excode_ipfunc`, `ex_ipfunc` |
| `utils/tools.hpp` | `floor_log2` *(tests)* |
| `utils/cpu_features.hpp` | `cpu::has_avx2`, `cpu::has_avx512_core`, `cpu::has_neon` *(tests)* |

## Not included

- `detail` namespaces and headers, and `rabitq_impl::*`. Their use binds a caller to one
  library revision.
- Per-ISA entry points such as `simd::fht_rotate_avx2`, which zvec's tests still call.
  Since 0.10 no installed header declares them. `Rotator<float>::rotate` dispatches to the
  best kernel for the CPU; there is no supported way to call a specific ISA.
- `mask_ip_x0_q`, `warmup_ip_x0_q_512` and the other kernels behind the inline
  estimators. The inline bodies of `split_single_fulldist` and `split_single_estdist` call
  them, so the library keeps exporting them while those bodies stay inline, but they are
  not interfaces of their own.
- The vendored Eigen under `third/Eigen`. It stays installed, and the CMake targets keep
  exporting its alignment settings, which zvec takes over for its own Eigen code by linking
  `rabitqlib::core`. Including it binds a program to the bundled snapshot.
- The inner index classes, which 0.10 no longer installs
  ([migration](../modular_migration.md#index-classes-no-longer-installed)); use the
  [supported index classes](../index/usage.md) instead.
- The C++ layer behind `rabitqlib.quant` (`quant::provisional` in
  `core/provisional/quantize.hpp` and `fastscan/provisional/quantize.hpp`), which follows
  the Python module and may change in any minor release.

## Changes in 0.10

Changes to listed members:

- `RotatorType` has a third value, `FhtBlockRotator` (2). A `switch` over `RotatorType`
  without a `default` may warn about it.
- `choose_rotator`'s default `type` is now `FhtBlockRotator` instead of `FhtKacRotator`.
  Callers that pass the type, as zvec does, are unaffected.
- `choose_rotator` with `RotatorType::FhtKacRotator` throws `std::invalid_argument` when
  `padded_dim` is more than twice the largest power of two not above `dim`, a shape 0.9
  accepted. Rotators of that shape saved by older versions still load through
  `rotator_impl::make_rotator_for_loading`.
- `Rotator` can no longer be subclassed by users: its constructors are private, and only
  the library's rotators implement it.
- `choose_rotator<float>`, `quant::faster_config`, `quant::quantize_split_single`,
  `quant::quantize_split_batch`, `rotator_impl::make_rotator_for_loading`, the
  `SplitSingleQuery<float>` constructor and the `SplitBatchQuery<float>` constructors,
  `reset` and `set_g_add` were inline and are now compiled in the library. Calls compile
  unchanged; programs link the library through the CMake targets as before.

Additions, which are not members of the list above because zvec does not use them, but
have the same provisional terms:

- `split_batch_estdist(batch_data, query_wrapper, estimated_distances, lower_bounds,
  ip_x0_qr)` takes the dimension and the high-accuracy mode from the prepared query, so
  they cannot disagree with it. The seven-argument form is unchanged and not deprecated.
- `qg_batch_estdist_mask` in `fastscan/estimator.hpp` scores a `QGBatchDataMap` batch like
  `qg_batch_estdist<float>` and also returns the mask of lanes whose estimate is not
  greater than a threshold. It rejects an unprepared or mismatched query.
- `ConstBatchDataMap<T>::data_bytes`, equal to `BatchDataMap<T>::data_bytes`.

Source-level changes:

- `split_batch_estdist` is now overloaded, so taking its address needs a cast to the
  intended signature.
- `BatchDataMap<T>::data_bytes` and `BaseDataMap<T>::data_bytes` throw `std::length_error`
  when the size does not fit in `size_t`, instead of returning a wrapped value.
