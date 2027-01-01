# C++ migration guide

This guide collects the C++ changes since 0.7. [From 0.10 to 0.11](#from-010-to-011) and
[From 0.9 to 0.10](#from-09-to-010) list the steps for these releases; the sections after
them describe the move from 0.6.0 to 0.7.0 (see the
[0.7.0 release overview](releases/0.7.0.md)) and how later releases changed them.

The former full-library CMake alias and forwarding header paths are removed.
Version 0.7.0 introduces the stable float32 core API v1, reusing the existing
quantization algorithms and code interpretation. Persisted index formats remain
compatible with 0.6.0. Index count semantics are unified as described below.
Rebuild C++ consumers against 0.7.0; no cross-version C++ binary ABI is promised.

## From 0.10 to 0.11

0.11 removes the helpers that 0.10 deprecated and adds the optional `rabitqlib::ivf_ssd`
component. No installed header is removed or renamed. To upgrade a C++ program from 0.10:

1. Change `find_package(rabitqlib 0.10)` to `0.11`; the package accepts only its own minor
   version.
2. Rebuild every object file that includes RaBitQ-Library headers. No binary compatibility
   is promised.
3. Replace the removed functions. 0.10.1 marks each of them `[[deprecated]]`, so a build
   against it shows every use.

    | Header | Removed | Use instead |
    | --- | --- | --- |
    | `utils/space.hpp` | `load_unaligned_u64` | `std::memcpy` |
    | | `mask_ip_x0_q_old` | `mask_ip_x0_q`, with the same arguments |
    | | `vec_rescale`, `normalize_vec`, `excode_ipimpl::ip_fxi`, `reverse_bits`, `reverse_bits_u64`, `ip_x0_q`, `ip_bin_bin`, `ip_byte_bin`, `popcount` | No replacement |
    | `utils/warmup_space.hpp` | `warmup_ip_x0_q<BQuery>` | No replacement; `warmup_ip_x0_q_512` reads a different query layout |
    | `utils/tools.hpp` | `round_up_to_multiple_of<T>` | `round_up_to_multiple`, which returns `size_t` instead of `T` |
    | | `assert_integral`, `assert_floating`, `rand_integer`, `is_powerof2` | No replacement |

4. Include the standard headers you use. `core/rotator.hpp`, `core/estimator.hpp`,
   `utils/space.hpp` and `utils/tools.hpp` no longer bring in `<array>`, `<functional>`,
   `<thread>` and `<unordered_map>`; all but `core/rotator.hpp` also lose `<numeric>` and
   `<random>`; the two `utils` headers lose `<string>`; and `utils/tools.hpp` also loses
   `<cmath>`, `<cstdint>` and `<vector>`. These are the common ones, found with GCC 14; other
   standard libraries may differ.
5. If you search an `IvfIndex` with HNSW routing at an `nprobe` below 384, or at the default
   with fewer than 6,136 clusters, measure recall again: see [centroid routing](index/ivf.md#centroid-routing).

To use [IVF-SSD](index/ivf_ssd.md), build the library with `RABITQ_BUILD_IVF_SSD=ON` and
link `rabitqlib::ivf_ssd`. See the [full 0.11 notes](https://github.com/VectorDB-NTU/RaBitQ-Library/blob/v0.11.1/docs/docs/releases/0.11.0.md) for every change.

## From 0.9 to 0.10

0.10 compiles most numerical code into the libraries and installs 54 headers instead of
78. To upgrade a C++ program from 0.9:

1. Install 0.10 into an empty prefix, and change `find_package(rabitqlib 0.9)` to `0.10`;
   the package accepts only its own minor version. `cmake --install` does not remove the
   31 headers that 0.10 no longer installs, nor the 8 files of the vendored hnswlib, so a
   program that still includes one may compile against a stale copy and then fail to link.
2. Rebuild every object file that includes RaBitQ-Library headers. Class layouts and
   symbols change, and no binary compatibility is promised.
3. Link the component whose functions you call. `fastscan::pack_codes` and `unpack_codes`,
   the FastScan batch encoders and query classes, which 0.9 defined in headers, need
   `rabitqlib::fastscan`, which `rabitqlib::index` links. Without CMake, link
   `rabitq_index`, `rabitq_fastscan` and `rabitq_core` in that order and, when the library
   was built with OpenMP, the OpenMP runtime (for example with `-fopenmp`).
4. Replace what is no longer installed: see [headers](#headers-no-longer-installed),
   [index classes](#index-classes-no-longer-installed), and the clustering internals and
   `rabitq_impl` helpers and `one_bit_batch_code` under [internal headers](#internal-headers).
5. Include the headers whose declarations you use. The clustering, encoder, query and
   estimator headers and `index/training.hpp` bring in far fewer headers than in 0.9, and
   no header outside `core/detail/` brings in Eigen.
6. Use the types the templates are compiled for, as the
   [full 0.10 notes](https://github.com/VectorDB-NTU/RaBitQ-Library/blob/v0.11.1/docs/docs/releases/0.10.0.md#templates-limited-to-supported-types) list; other types
   fail with a `static_assert`.

The new installed headers are `clustering/parameters.hpp`, `clustering/qgemeans.hpp`,
`clustering/detail/emeans.hpp`, `clustering/detail/centroid_graph_cache.hpp`,
`core/detail/random_matrix.hpp`, `core/detail/unsupported_type.hpp` and
`fastscan/provisional/quantize.hpp`. The [full 0.10 notes](https://github.com/VectorDB-NTU/RaBitQ-Library/blob/v0.11.1/docs/docs/releases/0.10.0.md#c-changes)
describe the other C++ changes, including the new default rotator.

## Choose a component explicitly

```cmake
find_package(rabitqlib CONFIG REQUIRED COMPONENTS index)
target_link_libraries(my_app PRIVATE rabitqlib::index)
```

Replace `rabitqlib::rabitqlib` with the smallest component needed:

| Target | Contains | Dependency |
| --- | --- | --- |
| `rabitqlib::core` | Encoding, single-vector estimation, rotation and packing | Numerical helpers and essential SIMD |
| `rabitqlib::fastscan` | Batch layouts, packing/encoding adapters and FastScan/HACC scoring | core |
| `rabitqlib::index` | IVF-RaBitQ, HNSW-RaBitQ, SymphonyQG and clustering | fastscan and core |
| `rabitqlib::ivf_ssd` | IVF-SSD, since 0.11; Linux only, off by default (`RABITQ_BUILD_IVF_SSD`) | index and libaio |
| `rabitqlib::python` | Existing Python ANN extension; build-tree alias only | index |

The old implementation target `rabitq_headers` is also removed. C++ libraries remain
static. Python still uses `import rabitqlib`; it is not an exported C++ package component.

For a numerical library without ANN or OpenMP:

```bash
cmake -S . -B build-core -DCMAKE_BUILD_TYPE=Release \
  -DRABITQ_BUILD_INDEX=OFF -DRABITQ_BUILD_FASTSCAN=OFF \
  -DRABITQ_USE_OPENMP=OFF -DRABITQ_BUILD_SAMPLES=OFF \
  -DRABITQ_ENABLE_NATIVE_OPTIMIZATION=OFF \
  -DCMAKE_INSTALL_PREFIX="<new-empty-prefix>"
cmake --build build-core --parallel
cmake --install build-core
```

Enable FastScan separately if needed. ANN/Python still require OpenMP. A core-only
installation contains core and its header dependencies, including bundled Eigen;
it does not install FastScan, index or clustering headers. Since 0.10 no installation
contains the vendored hnswlib headers. Source-tree
presence of disabled modules does not make them part of the installed component.

Use a fresh install prefix during migration. CMake installation does not remove files
left by an older package, and stale headers can conceal a missing migration. Point each
consumer to the intended prefix and rebuild its CMake cache/objects accordingly.

## Replace old includes

Paths below are relative to `rabitqlib/`. Include the modules actually used instead of
relying on transitive declarations from a former umbrella header.

| Removed header | Replacement |
| --- | --- |
| `quantization/rabitq.hpp` | `core/encoder.hpp` for per-vector encoding; `fastscan/encoder.hpp` for batch encoding; `fastscan/fastscan.hpp` for accumulation/LUT functions |
| `quantization/data_layout.hpp` | `core/data_layout.hpp` for per-vector maps; `fastscan/data_layout.hpp` for `BatchDataMap`, `QGBatchDataMap` and their const variants |
| `quantization/pack_excode.hpp` | `core/pack_excode.hpp` |
| `utils/rotator.hpp` | `core/rotator.hpp` |
| `index/query.hpp` | `core/query.hpp` for single vectors; `fastscan/query.hpp` for batches |
| `index/estimator.hpp` | `core/estimator.hpp` for single vectors; `fastscan/estimator.hpp` for batches |
| `index/lut.hpp` | Use the batch-query interfaces in `fastscan/query.hpp` |
| `defines.hpp` | Include `core/metric.hpp`, `core/types.hpp` or `index/types.hpp` according to the types used; internal Eigen aliases live in `core/detail/eigen.hpp` |
| `core/pack_codes.hpp` | `fastscan/pack_codes.hpp` for 32-vector batch packing/unpacking |

New integrations should prefer [`core/api.hpp`](rabitq/core_api.md) and its versioned,
storage-neutral interface. Migrating an existing low-level caller to canonical headers
does not require changing its code bytes or factors. Batch scoring requires linking
FastScan; advanced core headers do not import that component for convenience.

## Public and implementation interfaces

### Encoding and shared types

The advanced two-factor batch adapter has also moved: include `fastscan/data_layout.hpp`
for `QGBatchDataMap` / `ConstQGBatchDataMap`, and `fastscan/encoder.hpp` for
`quant::quantize_qg_batch`. It is shared by FastScan, clustering and SymphonyQG, so it
does not belong exclusively to the index module. Its code packing, factor order and
record sizes are unchanged. The three-factor `BatchDataMap` / `ConstBatchDataMap` also
belong to `fastscan/data_layout.hpp`. Include `fastscan/encoder.hpp` for
`quantize_one_batch` and `quantize_split_batch`, and link `rabitqlib::fastscan` when
using this format. The fixed batch size, permutation and `pack_codes`/`unpack_codes`
are all in `fastscan/pack_codes.hpp`; no FastScan declarations remain in core.

Core retains single-vector `BinDataMap`, `ExDataMap` and `BaseDataMap`, per-vector
packing and generic encoding loops that do not impose a 32-vector format. Shared
unaligned value/array access resides in `utils/packed.hpp`. The v1 `SplitPacked` layout
is a per-vector sign/extra representation and remains part of core.

`index/types.hpp` supplies `PID`, `kPidMax` and `AnnCandidate` without importing Eigen.
Identifier width, candidate layout and marker semantics are unchanged. The advanced
`exact_nn` helper now requires `index/detail/exact_nn.hpp` instead of `utils/space.hpp`;
0.10 no longer installs it ([see below](#headers-no-longer-installed)).
Metric definitions move to `core/metric.hpp`; `ScalarQuantizerType` now resides in
`core/types.hpp`. The unused `BIT_ID` macro and internal `LOWBIT` macro are removed.
The new `core/api.hpp` exposes the stable v1 interface; it was not present in 0.6.0.

Only `core/api.hpp`'s documented v1 surface has the new source-stability guarantee.
Other core/fastscan/index module interfaces remain available as advanced interfaces;
they are not implicitly frozen by that promise. The
[provisional advanced API](rabitq/advanced_api.md) lists the ones integrations use.

Query metric arguments use `MetricType`. `SplitSingleQuery` no longer accepts
integer arguments; pass `METRIC_L2` or `METRIC_IP`.

### Index headers

IVF-RaBitQ, HNSW-RaBitQ and SymphonyQG operations now compile into `rabitqlib::index`. Their
main headers no longer import numerical implementations, search scratch, Eigen
or hnswlib. This implementation move preserves method signatures and file formats.

Include the types you use explicitly:

| Types | Header |
| --- | --- |
| `RotatorType`, `quant::RabitqConfig`, scalar quantizer choices | `core/types.hpp` |
| `ivf::InitializerType` | `index/ivf/types.hpp` |
| SymphonyQG query helpers | `fastscan/query.hpp` |

Explicit includes of `core/rotator.hpp` and `core/encoder.hpp` still expose their
associated types. HNSW-RaBitQ backend
search templates are private in `src/index/hnsw/hnsw_search_impl.hpp`.

<a id="removed-hnsw-members"></a>

### Removed HNSW-RaBitQ members

HNSW-RaBitQ no longer exposes `HierarchicalNSW::rawDataPtr_`, `ResultRecord`, `Candidate`,
or `BoundedKNN` as public interfaces. The construction pointer and search helpers
are private implementation details. This is a C++ source compatibility break:
code that accessed those members must stop doing so. Pass construction input through
`construct()` (0.7–0.9) and consume the distance/label pairs returned by `search()`;
there are no public replacements for the internal candidate types. 0.10 no longer installs
`HierarchicalNSW`; use `HnswIndex`
([see below](#index-classes-no-longer-installed)). Construction borrows its
input buffers only until the synchronous call returns or throws. This visibility
change does not alter persisted indexes or the Python API.

### Internal headers

Internal headers have explicit ownership:

| Implementation | Location |
| --- | --- |
| Quantization implementation | `core/detail/` |
| Eigen aliases used by numerical implementations | `core/detail/eigen.hpp` |
| Core dispatchers behind public headers | `core/detail/simd/` |
| FastScan estimator dispatchers and the `Lut` class declaration | `fastscan/detail/` |
| Per-ISA declarations and the other dispatchers (private since 0.10) | `src/simd/`, `src/fastscan/` and `src/index/` |
| FastScan LUT, query and code-packing implementations (compiled since 0.10) | `src/fastscan/` |
| FastScan batch-encoder adapter (private since 0.10) | `src/fastscan/encoder_internal.hpp` |
| Visited sets and the HNSW-RaBitQ traversal function type (private since 0.10) | `src/index/` |
| IVF initializers, PiPNN, `exact_nn`, the HNSW query cache, search buffers, the SymphonyQG search scratch, the visited-set pool and shared scheduling (private since 0.10) | `src/index/` |
| Non-template dispatcher implementation and private resolver | `src/simd/`, `src/fastscan/` and `src/index/` |
| Exact encoder scratch and library-only encoder helpers (private since 0.10) | `src/core/` |
| QG batch correction shared by the FastScan backends (private since 0.10) | `src/fastscan/qg_estimator.hpp` |
| Clustering implementation: k-means and e-means members, training workers, the centroid-graph assigner and library-only helpers (compiled since 0.10) | `src/clustering/` |

The old `simd/*` public paths, `fastscan/{simd,estimator_dispatch,lut}.hpp`,
`quantization/rabitq_impl.hpp` and index-specific `utils/{buffer,hashset,visited_*}.hpp`
paths are removed. Callers using these internals should migrate to supported module
operations; direct use of `detail/` binds a caller to that implementation revision.
Some detail headers must be installed because public templates include them. Installation
does not turn them into a stable extension API. In 0.10, `rabitq_impl::one_bit::one_bit_compact_code`
and `one_bit_compact_codes` accept only `uint8_t`, `uint16_t`, `uint32_t` and `uint64_t` code
words with `float` or `double` data; other code types, which 0.9 passed on unchecked, fail to
compile. `one_bit_compact_codes` is compiled in `rabitqlib::core` and takes `T*` or
`detail::PackedArrayView<T>` (the factor accessors of `BatchDataMap`) for each of
`f_add`, `f_rescale` and `f_error`, in any combination; other accessors, such as vector
iterators, fail to compile. With `Parallel = true` it encodes on OpenMP threads when the
library was built with `RABITQ_USE_OPENMP`, whatever the caller's own OpenMP setting.

0.10 compiles the `rabitq_impl` encoders in `rabitqlib::core` and no longer installs their
library-only helpers: `rabitq_impl::CodeFactorTerms`, `code_factor_terms`, `direct_rescale`,
`kConstEpsilon`, `one_bit::one_bit_code_with_factor_into`,
`ex_bits::best_rescale_factor_with_scratch`, `quantize_ex_with_scratch`,
`ex_bits_code_with_norm`, `code_with_factor_from_residual`, `event_sweep` and `kTightStart`,
`total_bits::rabitq_full_impl_with_scratch` and `xy_bits::validate_bit_size`, and
`core/detail/scratch.hpp` with `Scratch`, `ScratchAllocator`, `scratch_array`,
`event_sweep_buffers` and `RescaleEvent`. They have no replacement; call the encoders in
`core/encoder.hpp` or the remaining `rabitq_impl` functions.

0.10 also removes `rabitq_impl::one_bit::one_bit_batch_code` from the installed headers. It
wrote only the sign codes of any number of vectors, in `fastscan::pack_codes` order, and
passed each vector's factors to caller accessors. Its replacements:

- To fill a `BatchDataMap` record, call `quant::quantize_one_batch`; for a `QGBatchDataMap`
  record, `quant::quantize_qg_batch`. Each call encodes at most `fastscan::kBatchSize` (32)
  vectors into one block, factors included, so loop over the input in chunks of 32.
- To keep storing the factors yourself, call
  `rabitq_impl::one_bit::one_bit_compact_codes<T, uint8_t, Parallel>` and then
  `fastscan::pack_codes`, which is what the removed function did.

0.10 compiles the clustering classes into `rabitqlib::index`. The headers in `clustering/`
declare RaBitQKMeans, QGKMeans and the new QGEMeans, their parameters and the `LloydKMeans`
and `EMeans` templates. These 0.9 internals are no longer installed:
`clustering::detail::l2norm_sqr_f64`, `euclidean_sqr_f64`, `exact_assign`,
`sample_training_points`, `should_terminate_by_objective` and `copy_shared_parameters` from
`clustering/detail/kmeans.hpp`, and `qgkmeans::detail::qg_quantization_bits`
and `QuerySumCache` from `clustering/qgkmeans.hpp`. `qgkmeans::detail::CentroidGraphCache`, the
graph cache a trained QG model keeps, becomes `clustering::detail::CentroidGraphCache`, which the
new `clustering/detail/centroid_graph_cache.hpp` only declares.
`rabitqkmeans::detail::RaBitQAssignment` and `qgkmeans::detail::QGAssignment` are now policy
types without a constructor or member functions; their training classes are library-only, and
`LloydKMeans` and `EMeans` link only for the library's own policies. `qgkmeans::QGAssigner`
keeps its interface and holds its implementation behind a pointer (still movable, not
copyable). The clustering headers no longer bring in FastScan, rotator, OpenMP, SymphonyQG
graph, builder, search-scratch, visited-set or numerical utility headers
(`clustering/rabitqkmeans.hpp` also no longer brings in `core/metric.hpp`, `<string>` or
`<stdexcept>`), and `index/training.hpp` includes only `clustering/parameters.hpp` and `core/metric.hpp`: include the
headers whose declarations you use.

<a id="headers-no-longer-installed"></a>

0.10 also stops installing the headers that no installed header needs. The library still
compiles them, from `src/`:

- `index/ivf/initializer.hpp` (`ivf::Initializer`, `FlatInitializer`, `FlatRaBitQInitializer`,
  `HNSWInitializer`, `resolve_initializer_type`) and `index/ivf/detail/hnsw_sidecar.hpp`.
  `ivf::InitializerType` remains in `index/ivf/types.hpp`.
- `index/hnsw/hnsw_quant.hpp` (`hnsw::detail::QuantQuery`).
- `index/detail/exact_nn.hpp`, `parallel_for.hpp` (`index_detail::parallel_for`),
  `visited_pool.hpp` (`VisitedSetPool`) and `visited_set_epoch.hpp`
  (`EpochBasedVisitedSet`).
- `index/symqg/detail/pipnn.hpp` and `search_scratch.hpp` (`SearchScratch`,
  `SearchScratchView`), `index/detail/buffer.hpp` (`buffer::SearchBuffer`), and
  `parallel_exception.hpp` (`index_detail::ParallelException`). No installed header
  declares them any more; call `SymqgIndex::search` instead of
  `QuantizedGraph::search_with_scratch` and `symqg::detail::search_with_workspace`.
- `index/detail/hnsw_dispatch.hpp` (`hnsw::detail::search_knn_sorted` and its per-ISA
  variants, and `hnsw::detail::SearchLayersFn`).
- `core/detail/simd/matrix_dispatch.hpp`, `quantization_dispatch.hpp` and
  `warmup_dispatch.hpp`, `core/detail/quantized_level.hpp`,
  `core/detail/fast_scale_table.hpp` and `core/detail/scratch.hpp` (the exact encoder
  scratch).
- `fastscan/detail/lut_prepare.hpp`, `fastscan/detail/simd.hpp` (the per-ISA FastScan
  kernels), `fastscan/detail/qg_estimator.hpp` and `fastscan/detail/encoder.hpp`
  (`one_bit_batch_code`, [see above](#internal-headers)).
- The vendored hnswlib (`third/hnswlib/`). Index installations carry its license as
  `share/doc/rabitqlib/hnswlib-LICENSE`, and wheels as `rabitqlib/licenses/hnswlib.txt`.
  `add_subdirectory` and FetchContent builds still see it in the source tree. The library
  compiles its copy under a namespace of its own, so a program that links
  `rabitqlib::index` can also use upstream hnswlib.

These headers served the library's own encoding, IVF routing, search, graph construction
and scheduling and have no replacements. Use the IVF-RaBitQ, HNSW-RaBitQ and SymphonyQG
classes instead, or keep a copy of what you need (for hnswlib, the upstream project). Index
behavior and file formats are unchanged; scheduling behavior is unchanged, and custom
thread-pool and SIMD registration remain unsupported.

The dispatch headers that remain, `core/detail/simd/{space,rotator,pack_excode}_dispatch.hpp`
and `fastscan/detail/estimator_dispatch.hpp`, no longer declare the per-ISA variants
(`*_generic`, `*_avx2`, `*_avx512`, `*_neon`), except `simd::unpacking_excode_generic`. Call
the functions that select a backend at run time: for example, `Rotator<float>::rotate`
instead of `simd::fht_rotate_avx2`.

<a id="index-classes-no-longer-installed"></a>

0.10 also stops installing the index classes behind `IvfIndex`, `HnswIndex` and
`SymqgIndex`, and the headers only they needed. The library compiles them from `src/index/`,
without a compatibility promise:

- `index/ivf/ivf.hpp` (`ivf::IVF`) and `index/ivf/cluster.hpp` (`ivf::Cluster`).
- `index/hnsw/hnsw.hpp` (`hnsw::HierarchicalNSW`).
- `index/symqg/qg.hpp` (`symqg::QuantizedGraph`, `symqg::QuantizedQuery`) and
  `index/symqg/qg_builder.hpp` (`symqg::QGBuilder`).
- `index/detail/visited_set.hpp`, `visited_set_fwd.hpp` and `visited_set_hash.hpp`
  (`HashBasedVisitedSet`, `VisitedSet`).

`index/detail/hashset.hpp` and its `HashBasedBooleanSet` alias of `HashBasedVisitedSet` are
deleted. No `index/detail/` or `index/hnsw/` directory is installed any more; `index/ivf/types.hpp`
and `index/symqg/types.hpp` remain. Use the supported classes in `index/ivf_index.hpp`,
`index/hnsw_index.hpp` and `index/symqg_index.hpp` ([IVF-RaBitQ](index/ivf.md),
[HNSW-RaBitQ](index/hnsw.md), [SymphonyQG](index/qg.md)). They read every file the removed
classes wrote and write the same format:

| Removed class | Supported class |
| --- | --- |
| `ivf::IVF` constructor, `train`, `set_centroids`, `add`, `remove`, `reserve` | `IvfIndex` constructor, `train`, `set_centroids`, `add`, `remove`, `reserve_cluster` |
| `ivf::IVF::search` and `search_batch` with `nprobe` | `IvfSearchOptions::nprobe` in `IvfIndex::search` |
| `ivf::IVF::construct` with explicit cluster IDs | `IvfIndex::set_centroids`, then `add` with `AddOptions::cluster_ids` |
| `hnsw::HierarchicalNSW` constructor, `train`, `set_centroids`, `add`, `remove`, `resize` | `HnswIndex` constructor, `train`, `set_centroids`, `add`, `remove`, `reserve`, `shrink_to_fit` |
| `hnsw::HierarchicalNSW::search` with `ef_search` | `GraphSearchOptions::ef_search` in `HnswIndex::search` |
| `hnsw::HierarchicalNSW::construct` | `HnswIndex::set_centroids`, then `add` with `AddOptions::cluster_ids` |
| `symqg::QuantizedGraph` with `QGBuilder::build` | `SymqgIndex::add`, which builds the graph once |
| `QuantizedGraph::set_ef`, then `search` or `search_batch` | `SymqgIndex::search` with `GraphSearchOptions::ef_search` |
| `load` and `save` of each class | `load` and `save` of the supported class. There `load` is static and returns the index: write `auto index = IvfIndex::load(file)`. `index.load(file)` compiles but leaves `index` unchanged; releases after 0.11.1 mark `load` `[[nodiscard]]`, so compilers warn about it |

These have no public replacement:

- **The rotator.** New indexes always use the FHT/block rotator (`FhtBlockRotator`). Files
  with FHT/Kac or matrix rotation still load and keep their rotator, but no supported class
  creates them.
- **Dimensions below 64 or above 65536.** The FHT/block rotator accepts 64 to 65536
  dimensions. `ivf::IVF` and `symqg::QuantizedGraph` indexed other dimensions with the
  matrix rotator (HNSW-RaBitQ always used FHT/Kac, from 64 dimensions). Their files still
  load; only releases up to 0.8 could save more than 65536 dimensions, which index format
  2 does not allow.
- **Building a graph in steps.** `QGBuilder::build(num_iter)`, `reset`, `refine` and
  `QuantizedGraph::set_ep`, which choose the refinement iterations, rebuild an existing
  graph from new data or move its entry point. `SymqgIndex::add` builds once with the
  default refinement.
- **Rebuilding a loaded index in place**, which `construct` did. Create a new index from
  the vectors instead.
- **The visited sets** and the other helpers listed above.

## Unified index counts

All three indexes now share the [count contract](index/usage.md#index-counts)
in C++ and Python.

Compared with the 0.6.0 Python API, IVF-RaBitQ adds `num_points` and `num_stored_points`,
HNSW-RaBitQ adds `num_stored_points`, and SymphonyQG adds `max_elements` and
`num_stored_points`. 0.9 removes the Python `max_elements` property; see the
[migration guide](python_migration.md#from-08-to-09).

**HNSW-RaBitQ `num_points` now excludes removed records.** Use `num_stored_points` for
ID bounds, append offsets, and minimum resize capacity. Use `num_points` for a
live count, without subtracting a separate deletion counter.

In 0.7, the IVF-RaBitQ constructor keyword `max_elements` still specified the required
initial build size; 0.8 deprecated it and 0.9 removed it (see the [migration guide](python_migration.md)). SymphonyQG's C++ `num_vertices()` still returns the configured graph
size for builders; 0.10 no longer installs that class
([see above](#index-classes-no-longer-installed)).
Existing index files need no conversion: loading recovers
counts from their removal markers.

## Downstream rollout

Pin the release you migrate to in downstream migration PRs and validate the affected
integration entry points with their maintainers.
Projects that have not migrated can continue pinning their supported old release.

The conformance suite preserves the frozen v1 source consumer and historical index
fixtures. It also verifies component link closure, absent retired targets/headers,
standalone installed headers, and independent add_subdirectory/FetchContent/package
consumers. Historical release notes and the v0.5.2 fixture generator deliberately retain
their old target names: those documents/tools describe or build the historical release.
