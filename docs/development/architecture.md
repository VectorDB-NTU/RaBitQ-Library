# Architecture

Where the code lives, and the rules for module dependencies and the stable core API.
Part of the [development reference](../development.md).

## Project and code map

RaBitQ-Library is a C++17 library with Python bindings (`rabitqlib`) for compact vector
quantization and approximate nearest-neighbor search. It provides one-bit and multi-bit RaBitQ
encoding and IVF, HNSW, SymphonyQG, and IVF-SSD indexes. It targets x86-64 with runtime
AVX2/AVX-512 dispatch and Linux/macOS ARM64 with NEON and portable scalar kernels. Native
Linux AArch64 C++ and installed-wheel CI validate that platform.
RaBitQ rotates vectors and quantizes residuals relative to centroids; compact codes and correction
factors estimate L2 distance or inner product.

| Path | Responsibility |
| --- | --- |
| `include/rabitqlib/core/api.hpp` | Stable float32 v1 API; code/factors separate, caller workspace, source compatibility |
| `include/rabitqlib/core/provisional/`, `fastscan/provisional/` | Provisional quantization API (`quant::provisional`) behind `rabitqlib.quant`, the FastScan part in the FastScan module; may change in any minor release and is not part of v1 |
| `include/rabitqlib/core/` | Per-vector encoding, query/estimation, rotation and per-vector byte layouts |
| `include/rabitqlib/fastscan/` | All 32-vector batch layouts, encoding adapters, packing, LUT/estimation and FastScan/HACC |
| `include/rabitqlib/core/types.hpp`, `core/detail/eigen.hpp` | Numerical configuration/types and internal Eigen aliases, respectively |
| `include/rabitqlib/index/types.hpp` | Point IDs, add and graph search options, and ANN candidate values; no Eigen dependency |
| `include/rabitqlib/index/format_error.hpp`, `index/training.hpp` | `FormatError`, thrown when an index file is damaged, mismatched or unreadable by this release; the default centroid training parameters of `IvfIndex`, `HnswIndex` and `IvfSsdIndex` (`default_training_parameters`) |
| `include/rabitqlib/index/ivf_index.hpp` | `IvfIndex`, the supported C++ IVF API: the Python workflow over `ivf::IVF` |
| `include/rabitqlib/index/hnsw_index.hpp` | `HnswIndex`, the supported C++ HNSW API: the Python workflow over `hnsw::HierarchicalNSW` |
| `include/rabitqlib/index/symqg_index.hpp` | `SymqgIndex`, the supported C++ SymphonyQG API: the Python workflow over `symqg::QuantizedGraph<float>` and `QGBuilder` |
| `include/rabitqlib/index/ivf_ssd_index.hpp` | `IvfSsdIndex`, the supported C++ API of the `ivf_ssd` component (Linux, libaio) over the private engine in `src/index/ivf_ssd/`; its `Routing` enumeration is in `index/ivf_ssd/types.hpp` |
| `include/rabitqlib/clustering/` | Declarations of RaBitQKMeans flat assignment, QGKMeans graph assignment, shared Lloyd training (`LloydKMeans` in `detail/kmeans.hpp`), mini-batch e-means (`EMeans` over a pluggable assignment in `detail/emeans.hpp`) and the centroid-graph cache QGKMeans and QGEMeans models keep (`detail/centroid_graph_cache.hpp`) |
| `src/clustering/` | Compiled k-means: the shared helpers (`kmeans.cpp`, library-only declarations in `kmeans_internal.hpp`), the `LloydKMeans` members (`lloyd_kmeans_internal.hpp`, explicitly instantiated in `rabitqkmeans.cpp` and `qgkmeans.cpp`), the training `Worker` of each Lloyd assignment policy (`rabitqkmeans_internal.hpp`, `qgkmeans.cpp`), the centroid-graph assigner, query-sum cache and graph cache (`qg_assigner.cpp`, classes in `qg_assigner_internal.hpp`), and QGEMeans: the e-means functions, the `EMeans` members and the QGEMeans worker (`qgemeans.cpp`, compiled with `-ffp-contract=off`, declarations in `emeans_internal.hpp` and `qgemeans_internal.hpp`) |
| `include/rabitqlib/index/{ivf,symqg}/types.hpp` | IVF routing and SymphonyQG initialization choices of the supported classes |
| `include/rabitqlib/{core,fastscan}/detail/` | Module-owned implementation headers; no public stability promise |
| `src/core/` | Compiled stable core v1 API and provisional API implementations (blob container, checksums and validation in `blob.*`, `crc32.hpp`, `validation.hpp`), the frozen `faster_config` scale table, and `detail::random_gaussian_matrix` (`random_matrix.cpp`); the vectorizable non-template functions of `core/encoder.hpp`, `core/pack_excode.hpp` and `core/detail/rabitq_impl.hpp` (`encoder.cpp`, `pack_excode.cpp`, `rabitq_impl.cpp`); the `core/detail/rabitq_impl.hpp` encoder templates for their fixed types (`rabitq_impl.cpp`; `one_bit_compact_codes` in `rabitq_impl_codes.cpp`), the `core/encoder.hpp` encoder and reconstruction templates for theirs (`encoder.cpp`), the constructors, assignments and `set_g_add` of `SplitSingleQuery<float>` (`query.cpp`), the rotators and `choose_rotator` (`rotator.cpp`), with the helpers only the library calls in `rabitq_impl_internal.hpp`, the caller-backed v1 workspace in `scratch.hpp`, and the rotator type table and rotator blob layout in `rotator_traits.hpp` |
| `docs/formats.md` | Versioned byte formats: `rabitqlib.quant` raw arrays and blobs, and index format 2, the file format every index writes |
| `src/simd/` | Core kernels, dispatch, the private shared resolver, and the declarations of per-ISA variants (`*_backends.hpp`, `*_dispatch.hpp`) |
| `src/fastscan/` | FastScan kernels, batch estimators, and paired backend selection; the `Lut`, `BatchQuery` and `SplitBatchQuery` members for their fixed types and `pack_lut<double>` (`lut.cpp`, `query.cpp`), `pack_codes` and `unpack_codes` (`pack_codes.cpp`), `qg_batch_estdist<double>`, the five-argument `split_batch_estdist` and the checked `qg_batch_estdist_mask` (`estimator.cpp`), the provisional `quant::provisional::pack_fastscan_blocks` behind `rabitqlib.quant` (`provisional.cpp`, declared in `include/rabitqlib/fastscan/provisional/`), the batch encoders `quantize_one_batch`, `quantize_qg_batch` and `quantize_split_batch` (`encoder.cpp`, and `encoder_parallel.cpp` for the OpenMP ones) with their private adapter (`encoder_internal.hpp`), the QG batch correction the estimators share (`qg_estimator.hpp`), and the private declarations of the kernels (`fastscan_simd.hpp`, `estimator_backends.hpp`, `lut_prepare.hpp`) |
| `src/index/` | Compiled IVF/HNSW/SymphonyQG operations and private search kernels, in `ivf/`, `hnsw/`, `symqg/`, `format/` and `common/`; the supported classes (`*_index.cpp`, shared helpers in `index_facade.hpp`), the index format 2 container (`format2.*`), each index's file reading and writing (`{ivf,hnsw,symqg}_format.cpp`, earlier layouts in `*_legacy.cpp`; the removal marker and inline storage sizes IVF's files share in `ivf_internal.hpp`), cosine normalization (`cosine.hpp`), writing to a temporary file renamed into place on save (`file_replacement.hpp`), the IVF initializers with their cluster-count thresholds (`ivf_initializer.hpp`) and HNSW sidecar checks (`hnsw_sidecar.hpp`), the search buffer (`search_buffer.hpp`) and SymphonyQG search scratch (`search_scratch.hpp`), the HNSW search dispatch declarations (`hnsw_dispatch.hpp`), the unsupported index classes behind the supported ones (`ivf.hpp` with `ivf_cluster.hpp`, `hnsw.hpp`, `symqg.hpp`, `symqg_builder.hpp`: construction, in-memory record layouts, search, save and load; no compatibility promise), the stored metric (`stored_metric.hpp`), and helpers no installed header needs (scheduling, OpenMP exception capture, candidate ordering, PiPNN, `exact_nn`, the HNSW query cache and traversal function type, and the visited sets with their pool) |
| `src/index/ivf_ssd/` | `IvfSsdIndex` (`ivf_ssd_index.cpp`) and its engine: page and record layout, per-point codec, routing (Flat, HNSW, IRQ), records kept between `add` and `save`, the build that `save` writes, persistence, the libaio and `O_DIRECT` layer (`aio.cpp`) and search |
| `src/utils/` | Generic CPU feature detection, thread-count resolution, and the compiled bodies of `utils/space.hpp` and `input_checks.hpp` |
| `include/rabitqlib/utils/` | Shared allocation, I/O and numerical helpers; index visited sets live in `src/index/` |
| `python_bindings/` | pybind11 extension: the module entry point with `FormatError` and the thread-count helpers, which registers the other parts (`rabitq_bindings.cpp`), the supported index classes (`ivf_bindings.cpp`, `hnsw_bindings.cpp`, `symqg_bindings.cpp`), the native k-means classes (`kmeans_bindings.cpp`), the clustering wrappers in `__init__.py`, type stubs (`__init__.pyi`, `quant.pyi`) and the provisional `rabitqlib.quant` module (`quant_bindings.cpp`, `quant.py`) |
| `sample/cpp/`, `sample/python/` | Usage examples |
| `benchmarks/` | ANN and k-means benchmark workflows (Python), the standalone core benchmark (`core/`) and the component hot-path benchmarks (`hotpaths/`); see `benchmarks/README.md` |
| `tests/` | C++ reference/unit tests (`unit/`), Python tests (`python/`), frozen fixtures (`fixtures/`), and consumer, dispatch, failure and allocation tests; see [Test structure](../../tests/README.md#test-structure) |
| `docs/docs/` | MkDocs site sources |
| `docs/python_api.py` | MkDocs hook that renders `python_bindings/*.pyi` as the Python API reference (`docs/docs/api/`) without importing the package; it fails when a public name has no entry there |
| `docs/maintaining.md` | CI routing, required checks, pull request labels and releases |
| `cmake/` | The installed package configuration template (`rabitqlibConfig.cmake.in`), OpenMP discovery (`rabitqOpenMP.cmake`) and libaio discovery (`rabitqLibaio.cmake`) |
| `scripts/`, `.github/` | Format and analysis scripts, and the [consumer ISA probe](consumer-isa.md#consumer-isa-probe)'s probe list, allowlists and checker (`scripts/consumer_isa/`); CI workflows, actions and automation scripts (see `docs/maintaining.md`) |

## Stable core API changes

`core/api.hpp` is the source-stable float32 v1 boundary; the implementation is
`src/core/api.cpp`. See [its contract](../docs/rabitq/core_api.md). Keep the frozen
consumer, API unit tests and both `core_api_no_alloc_*` processes in the validation
matrix. The scalar allocation process forces cached dispatch onto the exact event
fallback. Do not replace that fallback with an approximate winner to avoid allocations.
Legacy and caller-backed paths share factor/search implementations. Validate numerical
parity against a saved pre-change build when changing those shared implementations.

Keep `tests/fixtures/core_api_v1/consumer.cpp` unchanged when extending v1; add tests.
Changes to v1 names, signatures, aggregate fields, enum values, buffer/code semantics
or allocation guarantees require an explicit API-major decision. Adding a `MetricType`
value that v1 rejects, as `METRIC_COSINE` does, is not such a change; keep v1's rejection
covered by `core_api_test.cpp`. The stable header
must not expose Eigen, record maps, ANN or ISA-specific types. Workspace APIs must
never silently allocate on the heap or spawn worker threads.

## Module build boundaries

CMake exposes `rabitqlib::core`, `rabitqlib::fastscan` (depending on core) and
`rabitqlib::index` (depending on FastScan). No upward header, object or symbol dependencies
are allowed. For core alone disable `RABITQ_BUILD_INDEX` and `RABITQ_BUILD_FASTSCAN`.
`rabitqlib::ivf_ssd` depends on index and links libaio privately. It is off by default;
`RABITQ_BUILD_IVF_SSD=ON` builds it on Linux. Only this component installs its headers and
`cmake/rabitqLibaio.cmake`. The installed package looks up libaio on the consumer's system
because static linking requires it there too.
Install only enabled components and their dependencies; core-only installs exclude
FastScan/index/clustering. No install contains the vendored hnswlib. Library sources and
their tests include it only through `src/index/ivf/hnswlib.hpp`, which compiles it under the
private namespace `rabitqlib_hnswlib` so that a program using upstream hnswlib cannot
replace the library's copies at link time.

Every C++ install carries the project license as `share/doc/rabitqlib/LICENSE`, FastScan
installs add `faiss-LICENSE` and index installs add `hnswlib-LICENSE`; Eigen's licenses stay
with its headers. `wheel.exclude` in `pyproject.toml` keeps all C++ development files out of
Python wheels, so `python_bindings/CMakeLists.txt` installs the notices of the vendored
and Faiss-based code, and of pybind11, in `rabitqlib/licenses`. Add the notice of new vendored
code in both places.
`benchmarks/core/` links only core.
Python is a MODULE extension with build-tree alias `rabitqlib::python` and import name
`rabitqlib`, not a C++ link library or installed C++ component.

The 0.7.0 refactor removed `rabitqlib::rabitqlib`, `defines.hpp`, `quantization/`,
`utils/rotator.hpp` and generic `index/{query,lut,estimator}.hpp` forwarders. Migrate
consumers to canonical `core/` and `fastscan/` headers and, for indexes, to the supported
`index/{ivf,hnsw,symqg}_index.hpp` classes ([Change an index API](indexes.md#change-an-index-api));
do not restore umbrellas/forwarders to bypass migration failures. See the
[migration guide](../docs/modular_migration.md).

**Core values**

Metric in `core/metric.hpp`; scalar quantizer, rotation and quantization configuration in
`core/types.hpp`; Eigen aliases in `core/detail/eigen.hpp`. No ANN IDs/candidates, QG batch
adapters or FastScan declarations/layouts in core.

**FastScan batches**

Two-/three-factor `BatchDataMap`/`QGBatchDataMap` layouts and encoders in
`fastscan/{data_layout,encoder}.hpp`; 32-vector packing, inverse packing, batch size and
permutation in `fastscan/pack_codes.hpp`; the batch-encoder adapter is private, in
`src/fastscan/encoder_internal.hpp`.
Core retains only per-vector encoding/packing.

**Index helpers**

ANN values in `index/types.hpp`, IVF initializer choices in `index/ivf/types.hpp`.
Since 0.10 the headers no installed header needs are private in `src/index/`: the index
classes behind the supported ones (`ivf.hpp`, `ivf_cluster.hpp`, `hnsw.hpp`, `symqg.hpp`,
`symqg_builder.hpp`) and their stored metric, the IVF initializers (`ivf_initializer.hpp`),
`exact_nn`, scheduling (`parallel_for.hpp`, `parallel_exception.hpp`), PiPNN, the search
buffer and SymphonyQG search scratch, the HNSW dispatch declarations, query cache and
traversal function type (`hnsw_search_layers.hpp`), and the visited sets with their pool.
HNSW must not import IVF for scheduling.

**Packed access**

`utils/packed.hpp` supplies generic unaligned value/array access for numerical layouts and
index records.

The supported index headers contain declarations and small accessors;
they must not import encoding, scoring, rotator implementation, search scratch, Eigen,
hnswlib or libaio. The `cp()` type comes from `clustering/parameters.hpp`, which includes only
standard headers, not from the k-means implementation. Operations compile in `src/index/{ivf/ivf,hnsw/hnsw,symqg/symqg}.cpp`,
their file reading and writing in `src/index/{ivf/ivf,hnsw/hnsw,symqg/symqg}_format.cpp` and `*_legacy.cpp`
(IVF's removal marker and the inline storage sizes its files share live in
`src/index/ivf/ivf_internal.hpp`), and the supported classes in
`src/index/{ivf/ivf,hnsw/hnsw,symqg/symqg,ivf_ssd/ivf_ssd}_index.cpp`, whose shared argument checks live in
`src/index/common/index_facade.hpp`; the IVF-SSD engine compiles in `src/index/ivf_ssd/`, where only
`aio.cpp` includes `libaio.h`; HNSW's per-ISA graph traversal
templates live in `src/index/hnsw/hnsw_search_impl.hpp`. Installed-consumer tests poison
implementation/vendor headers to check index header independence, and fail when a private
header or the vendored hnswlib is installed; `CoreModuleBoundary` also rejects batch
declarations copied into core without an upward include.

Clustering is part of `rabitqlib::index` and compiles in `src/clustering/`. The installed
headers declare the model classes (RaBitQKMeans, QGKMeans, QGEMeans), their parameters, the
`LloydKMeans` and `EMeans` templates, each assignment policy's `kName`, `ModelState` and a
forward-declared `Worker`, and the `CentroidGraphCache` a QG model state holds; the workers,
the centroid-graph assigner and every member definition stay in `src/clustering/`. A cached
centroid graph keeps no builder or search scratch. `clustering_header_boundary` in the
installed-consumer tests poisons FastScan, rotator, OpenMP and numerical utility headers
for the three model headers and `index/training.hpp`.

`src/clustering/qgemeans.cpp` compiles with `-ffp-contract=off` (rationale in
`CMakeLists.txt`), and the rest of the library with its own flags. Any inline function that
file and another library source both emit is one ODR symbol, so the linker would keep
whichever rounding it found first. Every header that file includes, installed or private
(`kmeans_internal.hpp`, `emeans_internal.hpp`, `qg_assigner_internal.hpp`,
`qgemeans_internal.hpp`), therefore holds no inline function with a contractible
`a * b + c`, and the file instantiates no `std::` template that multiplies and adds floats
(such as the floating-point distributions): the e-means functions are defined once, out of
line, in that file, and the shared helpers in `kmeans.cpp` and `qg_assigner.cpp`.

Installed detail headers support templates and are not public APIs. Non-template dispatch
declarations needed by those headers also live in the owning module's `detail/` directory.
Backend tables, the shared resolver, per-ISA and other implementation-only declarations stay
in `src/`. Keep architecture source groups explicit: NEON LUT code belongs to `fastscan_neon.cpp`,
scalar-query preprocessing to `query_neon.cpp`. Dispatchers share the resolver/CPU predicates.

Eigen remains bundled. All CMake components export 64-byte Eigen alignment limits for
compatible storage/TLS allocation across native and generic translation units; retain
these definitions in installed exports and private Eigen namespaces in SIMD backends.

`RABITQ_USE_OPENMP` defaults to ON and is exported. Core/FastScan support OFF; ANN/Python
require ON. Guard optional numerical runtime calls and pragmas via `utils/openmp.hpp`;
OFF uses serial helpers and installed packages must neither find nor link OpenMP.
Do not provide global fake `omp_*` functions. Test both configurations, including
[installed consumers](../../tests/README.md#core-only-cmake-package-tests).
