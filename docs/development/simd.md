# SIMD kernels and dispatch

How to add a kernel, and how a backend is chosen, compiled and tested.
Part of the [development reference](../development.md).

## Add or change a SIMD kernel

1. Declare the backend-neutral entry point in a private header of the owning module under `src/`,
   or under its `detail/` headers if an installed header calls it
   ([Backend locations](#backend-locations)).
2. Update all applicable per-ISA declarations and generic/NEON/AVX2/AVX-512 implementations in
   `src/simd/` (core), `src/fastscan/` (FastScan), or `src/index/` (indexes).
3. Register selection and unsupported-CPU behavior in `src/simd/dispatch.cpp` when dispatched
   (batch scoring uses `src/fastscan/fastscan_dispatch.cpp`, HNSW-RaBitQ search uses
   `src/index/hnsw/hnsw_dispatch.cpp`).
4. If adding a translation unit, put it in the correct ISA source group and flags in
   `CMakeLists.txt`.
5. Add differential tests against a scalar or simple reference, including boundary dimensions,
   degenerate inputs, and every supported bit width.

Never execute a high-ISA implementation merely to test whether that ISA is supported; detection
must happen in generic code first.

Startup tests must exercise calls before `main()` and compare against independent
expected values. Use nonzero inputs and sentinel outputs so skipped work or a
constant-zero result cannot pass; finiteness alone is not a numerical oracle.
See `tests/core_consumer/core_static_init.cpp` and
`tests/dispatch/modules_static_init.cpp`. Use `ctest --no-tests=error` in validation
commands, including filtered and installed-consumer runs, so an empty selection
fails instead of appearing to validate the change.

## Dispatch conventions and coverage

### Backend locations

Public headers include four dispatch headers,
`include/rabitqlib/core/detail/simd/{space,rotator,pack_excode}_dispatch.hpp` and
`fastscan/detail/estimator_dispatch.hpp`, which declare dispatchers and one per-ISA
function: `unpacking_excode_generic`, which the inline `unpacking_rabitqplus_code` in
`core/pack_excode.hpp` calls directly and which has no dispatcher. All other per-ISA
variants (`*_generic`, `*_avx2`, `*_avx512*`, `*_neon`), and the float-to-uint8 distance,
matrix, rescale-search, LUT-preparation and HNSW search dispatchers, are declared in
private headers, which the backend parity tests include:
`src/simd/{space,rotator,pack_excode}_backends.hpp`,
`src/simd/{matrix,quantization,warmup}_dispatch.hpp`,
`src/fastscan/{estimator_backends,fastscan_simd,lut_prepare}.hpp` and
`src/index/hnsw/hnsw_dispatch.hpp`. Do not add per-ISA declarations to installed headers.
Backend tables, the shared resolver and other implementation-only declarations also stay
in `src/`. Keep core implementations in `src/simd/*_{generic,neon,avx2,avx512}.cpp` and FastScan
implementations in `src/fastscan/`. HNSW-RaBitQ keeps its existing
`src/index/` implementations and compatibility namespaces.

### Backend selection and startup

Select a cached function pointer through the private shared resolver in
`src/simd/dispatch_resolver.hpp`. Core, FastScan and HNSW-RaBitQ have separate dispatch translation units.
The x86 order is AVX-512, AVX2/FMA, then the portable generic implementation. ARM64
selects NEON for raw float and float-to-uint8 distances, FastScan, packed-code dot
products (1–8 extra bits), masked sums, binary warmup, HNSW-RaBitQ search, and FHT/block
and FHT/Kac rotation including sign flipping, query-bit transposition, uint8/uint16
scalar quantization, FastScan LUT construction, and the extra-bit rescale search.
Extra-code packing retains a portable scalar implementation.
Cache selection in thread-safe function-local statics, including tables; public calls must
work before `main()` regardless of translation-unit initialization order. Public wrappers
do not repeat feature checks.
Standard FastScan accumulation requires AVX2/FMA, AVX-512, or NEON and throws
`std::runtime_error` when no supported SIMD backend is available. Its scalar kernel
is retained as a correctness reference only, never as a runtime fallback. Failing loudly
is deliberate: a silent fallback would run every FastScan scan on the scalar reference
kernel with no signal to the caller, and every platform in the supported CPU baselines
provides one of these backends.

### CPU predicates and compiler flags

Preserve stricter predicates: population-count kernels need AVX512_VPOPCNTDQ, and HNSW-RaBitQ's
AVX-512 core variant also needs AVX2 for its warmup implementation. Do not infer support
from a backend name or from `__AVX*__` macros in a public header.
All AVX-512 backends require AVX2, which GCC/Clang also enable with `-mavx512f`.
MSVC's `/arch:AVX512` additionally requires AVX512VL and AVX512CD; keep these checks
synchronized with the compiler flags. This optional target follows the compiler-group
approach documented in [NumPy's MSVC compatibility rules](https://numpy.org/doc/1.26/reference/simd/build-options.html#on-x86-microsoft-visual-c-c).
Missing group features select the AVX2 fallback; they do not raise the library's minimum
CPU requirements. Native tuning defaults to on only for top-level builds (off under
`add_subdirectory` or FetchContent) and must be explicitly disabled for distributed
builds; release wheels already set it to off.

### Paired LUT production and consumption

FastScan selects one immutable private `Backend` in `src/fastscan/fastscan_backend.hpp`
and `fastscan_dispatch.cpp`. LUT production, HACC conversion, accumulation and batch
correction must be chosen as a compatible group. Standard LUTs share consecutive
16-entry tables; HACC has paired 32-byte planes (AVX2/generic/NEON) or grouped 64-byte
planes (AVX-512). These are transient query layouts, not persisted-code formats.
Do not select producer and consumer independently when adding a backend.

### Dispatch boundaries

Dispatch once at a generic operation boundary. Warm wrappers cache their selected
function pointer; keep feature selection and backend-table access in cold initialization.
A backend may directly compose an accumulator only when its LUT layout is established.
AVX-512 batch correction does so. Explicit AVX2/generic correction entry points also
accept host-prepared queries and intentionally retain host accumulation dispatch;
their function name alone does not specify the LUT format. Estimator templates require
explicit accumulator arguments so new call sites must make this choice deliberately.
Never bypass public dimension checks, unsupported-CPU errors or initialization safety.

### Hot-path measurements

Keep performance regression workloads in [component hot-path benchmarks](../../benchmarks/hotpaths/README.md).
Validate numerical results first, then inspect generated code and alternate comparable
baseline/candidate runs. Keep failed experiments and quality results. Fusion, inlining,
scratch reuse and dispatch changes need measurements across relevant vector sizes;
a short-vector improvement does not justify applying it to wider vectors.

### Implementation linkage

**Shared headers**

Put calculations and scratch-storage helpers outside the dispatcher. Shared implementation
headers use internal linkage so independently compiled backends retain their own bodies.
This includes public headers reached from ISA-flagged sources: keep their non-template
helpers `static inline` rather than plain `inline`.

**Templates in ISA-flagged sources**

Template code instantiated in an
ISA-flagged source must depend on a type local to that source, as the HNSW kernels do:
`src/index/hnsw/hnsw_search_*.cpp` keep their `Kernel` types in an anonymous namespace and
only traverse the graph. Query preparation, centroid distances, acquiring the visited set
and search buffer, and result formatting run in generic code
(`HierarchicalNSW::search_knn_sorted_with`). The visited set's cold table-growth and
epoch-reset paths are compiled once in `src/index/common/visited_set_hash.cpp`. Other calls inside a `Kernel` template
that do not depend on `Kernel`, such as search-buffer operations, stay safe only while
the compiler inlines them. `scripts/check-isa-symbols.sh` checks Release builds; see
[ISA symbol check](checks.md#isa-symbol-check).

**Installed headers**

Installed headers should not define code the compiler can vectorize, since each
consumer file compiled with other ISA flags emits its own weak copy
([Consumer ISA probe](consumer-isa.md#consumer-isa-probe)); compile it in the owning module's sources.

**Function templates for a closed set of types**

A public function template that serves a closed set of types declares an explicit
specialization for each, defined in the source file (an inline one may only forward, as
the float distances in `utils/space.hpp` call their dispatched kernels). Its primary
template only rejects: `static_assert(detail::kUnsupportedType<T>, "<name> supports only
...")`, so another type, or a listed type whose specialization is missing, fails to
compile (`utils/space.hpp`, `utils/input_checks.hpp`, `core/detail/random_matrix.hpp`,
`core/detail/rabitq_impl.hpp`, `core/encoder.hpp`, `choose_rotator` in `core/rotator.hpp`;
`core/query.hpp` declares the compiled members of `SplitSingleQuery<float>` as explicit
specializations, whose primary definitions only reject; `core/rotator.hpp` declares the
members of `MatrixRotator<T>`, explicitly instantiated for float and double; `tests/core_consumer/template_types.cpp` and the
`CoreTemplateTypeSets.*` tests check both).

FastScan follows the same rule:
`Lut<T>` and `BatchQuery<T>` (float and double) and `SplitBatchQuery<float>` are
explicitly instantiated in `src/fastscan/`, `fastscan::pack_lut`, `qg_batch_estdist`,
`quant::quantize_one_batch` and `quant::quantize_qg_batch` declare explicit specializations, and
`tests/core_consumer/fastscan_template_types.cpp` with the `FastScanTemplateTypeSets.*`
tests check them. The float-only FastScan entry points that only check and forward, the
five-argument `split_batch_estdist` and `qg_batch_estdist_mask`, are plain functions
compiled in `src/fastscan/estimator.cpp`, so they need no consumer ISA probe.

**Class templates closed at link time**

The internal class templates `clustering::detail::LloydKMeans` and `qgemeans::detail::EMeans`,
which serve closed sets of assignment policies, close those sets at link time instead: their
installed headers only declare the members, library sources define them (`LloydKMeans` in
the private `lloyd_kmeans_internal.hpp`, `EMeans` in `qgemeans.cpp`), the library explicitly
instantiates the supported specializations (`template class`), and the installed headers
declare those `extern template`. Another policy still compiles but
its members are undefined at link time; tests instantiate their own `LloydKMeans` policies
through the private header.

Special members of such a template may be defined outside the class as
`= default` and emitted by the explicit instantiation: MSVC emits them there, but not an
explicitly specialized member defaulted outside the class
(`template <> X<float>::X(X&&) noexcept = default;`, see `src/fastscan/lut.cpp`), which needs
a written body. GCC and Clang accept a `noexcept` move defaulted outside the class even when
a member's move may throw, so pair it with a `static_assert` that the members move without
throwing, as `src/clustering/` does for each policy's `ModelState`.

**FHT intrinsics**

The AVX FHT intrinsics in `src/simd/fht_kernels.hpp` use a private kernel namespace so that
each backend keeps its own copy. Rotation uses this implementation on GCC, Clang, and MSVC;
no assembler is required. Keep the FFHT attribution comment in the intrinsics
header intact. The intrinsics reimplement the transform following FFHT's stage
schedule without copying its code, so the header does not carry FFHT's MIT notice;
code copied from FFHT must bring that notice with it.

### Eigen isolation

Pass ordinary pointers, sizes, and library-owned query state across ISA boundaries. Never
pass Eigen matrix/packet objects between backends. The private matrix implementation
header includes Eigen under a namespace selected by each backend translation unit.
Otherwise, Eigen emits identically named out-of-line template helpers, which the linker
can merge across incompatible ISA builds.
Keep this isolation when adding matrix kernels; do not modify the vendor snapshot.
`src/core/rotator.cpp`, `src/core/rabitq_impl.cpp` and `src/utils/space.cpp` likewise
include Eigen under a namespace of their own, after every other header, so that a consumer
compiling Eigen with other flags cannot replace their copies. They use file-private aliases
rather than those of `core/detail/eigen.hpp`, and `rabitq_impl.cpp` and `space.cpp` fail to
compile if a header they include has already brought in Eigen under its own name.

### Public entry points

Preserve existing public names and namespaces, including legacy functions with `_avx` in
their name that now dispatch at runtime. The explicit `_avx2` and `_avx512` entry points
are for selected kernels and capability-guarded backend tests; no installed header declares
them.

### Kernel coverage

The current first-party kernel audit is summarized below. Dispatching an index operation
covers its arithmetic kernels, not every scalar loop in construction and search.

**Raw float and float-to-uint8 distances, norms, packed-code products**

Runtime AVX2/AVX-512/NEON selection; portable generic fallback.

**Quantizer rescale search**

SIMD bounded search; the certified scalar event sweep remains the fallback.

**Integer scalar quantization, extra-code packing, transpose, sign masks**

Existing runtime selection; byte layouts and rounding rules are unchanged.

**Standard and high-accuracy FastScan**

Runtime selection, including NEON float LUT construction; HACC LUT byte conversion remains
generic on ARM.

**IVF-RaBitQ and float SymphonyQG batch correction**

Complete estimator runs in the selected backend, with two exceptions: on ARM the correction
step is generic and only the accumulation uses NEON, and the masked SymphonyQG estimator
uses the AVX2 correction on AVX-512. Non-float template paths remain generic.

**FHT/block and FHT/Kac rotation**

Complete rotation and scaling run in selected ISA translation units; shared AVX intrinsics
preserve the FFHT butterfly order. FHT/block's cross-block gathers use thread-local scratch
that generic code allocates (`src/simd/fht_block_scratch.hpp`), and every backend runs the
same round sequence (`src/simd/fht_block_kernels.hpp`), so results are bit-identical.

**Float matrix rotation and PiPNN construction**

Matrix products, row norms, and lower-triangle pairwise distances use isolated matrix
backends.

**RaBitQKMeans and QGKMeans centroid updates**

Indexed float32 rows accumulate into float64 sums through the matrix backends, preserving
per-cluster point order without additional workspace.

**QGEMeans mini-batch updates**

Scalar float32 per-cluster sums in mini-batch member order, as the Faiss e-means reference;
objectives are summed per cluster, then in cluster order, so they do not depend on scheduling.

**HNSW-RaBitQ search and IVF-RaBitQ centroid routing**

Cached HNSW search selection; centroid routing uses the common raw-distance dispatcher.

**Quantization orchestration, reconstruction, non-float utilities**

Template/control code remains generic; no blanket native tuning or reduction-order rewrite.

**Graph scheduling, candidate queues, I/O, allocation, random initialization**

Generic control code; IVF-RaBitQ one-bit candidate insertion stays in a small compiled
function to avoid inlining-induced register spills; thread scheduling and seeds remain
caller-owned.

**Example KMeans training**

Explicit RaBitQKMeans flat, QGKMeans graph or QGEMeans mini-batch assignment; FAISS is an optional comparison
dependency only.

### Portable builds and test coverage

Portable wheels disable `RABITQ_ENABLE_NATIVE_OPTIMIZATION`. ARM64 builds exclude all
x86 source groups and use standard AArch64 NEON intrinsics, without Apple-only APIs.
macOS and Linux ARM64 have native C++ and installed-wheel CI. The reference suites
also exercise portable scalar kernels on x86, including byte-for-byte packing parity
with the selected x86 backend.

A portable build on the current CPU does not establish AVX2 coverage. For affected
backends, report which actually ran and which remain untested; use capability-guarded
backend tests or suitable hardware. Semantic kernel changes require an independent
reference and coverage of all implementations, packing boundaries and supported bits
when shared formulas, layouts or intended semantics change. A backend-local fix that
restores the existing contract needs independent-reference coverage of the corrected
implementation and its affected dimensions/bit widths; still audit the other backends
and consumers sharing that contract. If shared code changes, cover every affected
implementation. Keep portable builds and report unavailable backend coverage.
Keep portable reference tests on ARM; guard only explicit x86 calls. Synchronize ISA
source groups/flags with all three dispatchers and `src/utils/cpu_features.cpp`.
