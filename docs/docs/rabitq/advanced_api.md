# Provisional advanced API

The [stable core API v1](core_api.md) is the only frozen C++ interface. Integrations that
store their own record layouts or score 32-vector FastScan batches use advanced core and
FastScan interfaces instead. This page lists the advanced interfaces that real
integrations use, so that they can see what a release changes. The list is taken from the
symbols [zvec](../integrations/zvec.md) calls (zvec main
[`b74dea87`](https://github.com/alibaba/zvec/tree/b74dea87b18694a8c1a2037c444b99f9dedcac86),
2026-12-21, which uses RaBitQ-Library 0.10.1), plus the two-factor
FastScan interfaces that [its maintainers asked for](https://github.com/alibaba/zvec/issues/1001)
to build quantized graph search. Those are marked *(QG)* below.

These interfaces are **provisional**:

- They are not frozen. A minor release may change or remove them.
- Every release that changes one says so in its release notes, with the replacement. For
  example, 0.8.0 renamed `SplitBatchQuery::kbxsumq()` to `g_kbxsumq()` without an alias.
- The same holds for the [data layouts and numerical semantics](#data-layouts-and-numerical-semantics)
  behind them: a release that changes one says so even when no function signature changes,
  with migration steps where stored data or a caller's own kernels are affected.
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
| `fastscan/query.hpp` | `SplitBatchQuery<float>`: default constructor, `reset` with caller scratch, `set_g_add`, `lut` *(tests)*, `delta` *(tests)*, `g_add` *(tests)*, `g_error` *(tests)*, `g_kbxsumq` *(tests)*, `rotated_query` *(tests)*; `BatchQuery<float>` *(QG)*: constructors, `reset`, `set_g_add`, `padded_dim`, `lut`, `delta`, `sum_vl_lut`, `g_k1xsumq`, `g_add` |
| `fastscan/estimator.hpp` | `split_batch_estdist`, both forms; `qg_batch_estdist<float>` *(QG)*; `qg_batch_estdist_mask` *(QG)* |
| `fastscan/encoder.hpp` | `quant::quantize_split_batch`; `quant::quantize_qg_batch<float>`, with and without a centroid *(QG)* |
| `fastscan/data_layout.hpp` | `BatchDataMap<float>::data_bytes`; `QGBatchDataMap<float>` and `ConstQGBatchDataMap<float>` *(QG)*: constructor, `data_bytes`, `bin_code`, `f_add`, `f_rescale`. The factor accessors return unaligned views, not pointers; hold them with `auto`, because their types are in `detail`. Read them with `operator[]` or `copy_to`; the views of `QGBatchDataMap` also accept writes through `operator[]` |
| `fastscan/pack_codes.hpp` | `fastscan::kBatchSize` |
| `fastscan/fastscan.hpp` | `fastscan::accumulate` *(QG)* |
| `utils/space.hpp` | `euclidean_sqr<float>`, `dot_product<float>`, `select_excode_ipfunc`, `ex_ipfunc` |
| `utils/cpu_features.hpp` | `cpu::has_avx2`, `cpu::has_avx512_core`, `cpu::has_neon` *(tests)* |

## Data layouts and numerical semantics

Integrations store encoded records in their own files, and some score them with their own
kernels. The release notes therefore also cover changes to the following, under the terms
above.

| What | Defined in |
| --- | --- |
| Byte layouts and sizes of the per-vector records (`BinDataMap`, `ExDataMap`) and of the 32-vector batches (`BatchDataMap`, `QGBatchDataMap`) | [Record layouts](https://github.com/VectorDB-NTU/RaBitQ-Library/blob/main/docs/formats.md#record-layouts) and [FastScan blocks](https://github.com/VectorDB-NTU/RaBitQ-Library/blob/main/docs/formats.md#fastscan-blocks-version-1); a QG batch is a FastScan block without the `error` factors |
| FastScan code packing: the nibbles and the order of the 32 lanes | [FastScan blocks](https://github.com/VectorDB-NTU/RaBitQ-Library/blob/main/docs/formats.md#fastscan-blocks-version-1) |
| The standard lookup table and the estimate computed from it | [Below](#standard-lookup-table) |
| The meaning of the factors `f_add`, `f_rescale`, `f_error`, `f_add_ex` and `f_rescale_ex`, and of the query terms `g_add`, `g_error`, `g_k1xsumq` and `g_kbxsumq` | [Estimator](estimator.md) |
| The layout of the bytes `Rotator<float>::save` writes | [Rotator](https://github.com/VectorDB-NTU/RaBitQ-Library/blob/main/docs/formats.md#rotator-kind-1-version-1) |

Factor values and estimates may differ in their last bits between CPUs, compilers and
releases; such differences are not listed. The batch encoders leave the factors of unused
lanes unwritten, so clear the buffer of a partial batch first if you store it.

The library's own index files contain these records, batches and rotator bytes as they are,
so changing one of them also changes the file format: new releases must still read the old
files, and older releases must be able to reject the new ones. Tests load files saved by
earlier releases. This covers the library's files; an integration that stores these bytes
itself should record which library version wrote them. The lookup table is never stored, so
it can change more easily.

### Standard lookup table

`BatchQuery<float>::lut()` points to `padded_dim * 4` bytes: one table of 16 `uint8_t`
entries for each group of 4 query coordinates, in coordinate order. Entry `j` of group `i`
stands for the sum of the coordinates that `j` selects, where bit 3 of `j` selects
coordinate `4i` and bit 0 selects `4i + 3`. `delta()` is the largest of these sums over all
groups minus the smallest, divided by 255. Each entry is its sum minus the smallest, divided
by `delta()` and rounded to the nearest integer; if `delta()` is 0, as for a zero query, all
entries are 0. `sum_vl_lut()` is the smallest sum times the number of groups.
`SplitBatchQuery<float>` prepared with `use_hacc = false` builds the same table.

The rotated query must be finite. Otherwise `BatchQuery<float>` and, in either mode,
`SplitBatchQuery<float>` throw `std::invalid_argument` when they are prepared, since 0.8.0.

`fastscan::accumulate(codes, lut, sums, dim)` adds the selected entries of all groups into
one `int32_t` for each of the 32 lanes. `dim` must be a positive multiple of 16. Like the QG
estimators, it needs AVX2 with FMA, AVX-512 or NEON and throws `std::runtime_error` on other
CPUs. Groups are independent, so a caller may score a range of coordinates whose start and
length are multiples of 16 by advancing both pointers by 4 bytes per skipped coordinate, and
add up the sums of the ranges. The estimate of lane `i` is then

```cpp
float ip = query.delta() * sums[i] + query.sum_vl_lut() + query.g_k1xsumq();
float estimated_distance = f_add[i] + query.g_add() + f_rescale[i] * ip;
```

`set_g_add` takes the squared L2 distance between query and centroid, or
`1 - dot(query, centroid)` for inner product. This is what `qg_batch_estdist<float>`
computes; its kernels may round differently from this expression compiled elsewhere. The
layout of the table does not depend on the instruction set.

## Not included

- `detail` namespaces and headers, and `rabitq_impl::*`. Their use binds a caller to one
  library revision. This includes `Lut<T>`; `BatchQuery<float>` gives access to the same
  table and terms.
- The bytes of the high-accuracy lookup table, which `SplitBatchQuery<float>` builds by
  default and `fastscan::accumulate_hacc` reads. They depend on the instruction set chosen
  at run time, so only the library's own kernels may read them.
- Per-ISA entry points such as `simd::fht_rotate_avx2`. Since 0.10 no installed header
  declares them. `Rotator<float>::rotate` dispatches to the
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

## Changes in 0.11

No listed member, signature or data layout changes. Two source-level changes can still stop
a program from compiling:

- `core/rotator.hpp`, `core/estimator.hpp` and `utils/space.hpp` bring in fewer standard
  headers, among them `<array>`, `<functional>` and `<thread>`. Include the ones you use.
- The helpers that 0.10 deprecated in `utils/space.hpp`, `utils/warmup_space.hpp` and
  `utils/tools.hpp`, none of them listed here, are removed; the
  [migration guide](../modular_migration.md#from-010-to-011) names replacements.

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
  `quant::quantize_split_batch`, `quant::quantize_qg_batch`,
  `rotator_impl::make_rotator_for_loading`, the `SplitSingleQuery<float>` constructor and
  the `SplitBatchQuery<float>` and `BatchQuery<float>` constructors, `reset` and
  `set_g_add` were inline and are now compiled in the library. Calls compile
  unchanged; programs link the library through the CMake targets as before.

Additions, with the same provisional terms:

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
