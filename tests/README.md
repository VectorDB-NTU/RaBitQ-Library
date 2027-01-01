# RaBitQ Tests

This directory contains the C++ unit and integration tests and the Python
binding tests for RaBitQ Library.

Persistence tests include [frozen release-produced indexes](fixtures/persistence/README.md)
and search results, in addition to current round trips. C++ and installed-wheel
tests load the same fixtures, compare search results, and verify save/load migration
and rejection of truncated or unsupported formats.

## Prerequisites

- CMake 3.20 or newer for the `ctest --test-dir` commands below (4.2 or newer
  for the Visual Studio 2026 generator)
- A C++17 compiler with OpenMP support (GCC, Clang, or Visual Studio 2026)
- An x86-64 CPU with AVX2 and FMA (AVX-512 optional), or an ARM64 CPU on Linux or macOS
- Network access during the first configuration so CMake can download the
  GoogleTest 1.14.0 source archive

Linux CI additionally selects Clang 23 explicitly for portable builds, full C++
tests, installed consumers, and core/FastScan integrations with OpenMP ON/OFF.
This is a tested development toolchain, not a new minimum compiler requirement;
see [compiler and tool versions](../docs/development/checks.md#compiler-and-tool-versions).

OpenMP is optional for core/FastScan tests: configure `RABITQ_BUILD_INDEX=OFF` and
`RABITQ_USE_OPENMP=OFF`. ANN/Python testing retains the full prerequisites above.

On Windows, install Visual Studio 2026 with the Desktop development with C++
workload. Use MSVC for all C++ targets, including SIMD kernels.

On Ubuntu or Debian, install the required build tools with:

```bash
sudo apt-get update
sudo apt-get install -y git build-essential cmake libomp-dev
```

## C++ tests

### Quick start

Run from the repository root. All configurations disable native tuning to
exercise the portable runtime-dispatch build.

#### Windows (PowerShell)

```powershell
cmake -S . -B build -G "Visual Studio 18 2026" -A x64 -DRABITQ_BUILD_TESTS=ON -DRABITQ_ENABLE_NATIVE_OPTIMIZATION=OFF
cmake --build build --config Release --parallel
ctest --no-tests=error --test-dir build -C Release --output-on-failure
```

#### Linux

```bash
cmake -S . -B build -DRABITQ_BUILD_TESTS=ON -DRABITQ_ENABLE_NATIVE_OPTIMIZATION=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --no-tests=error --test-dir build --output-on-failure
```

#### Linux ARM64

Use a native AArch64 host with CMake, Ninja, a C++17 compiler, and OpenMP.
From the repository root:

```bash
test "$(uname -m)" = aarch64
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DRABITQ_BUILD_TESTS=ON -DRABITQ_BUILD_SAMPLES=OFF \
  -DRABITQ_ENABLE_NATIVE_OPTIMIZATION=OFF
cmake --build build --parallel 2
OMP_NUM_THREADS=2 ctest --no-tests=error --test-dir build --output-on-failure
```

Native Linux ARM64 CI runs the C++ suite and installed CMake consumer. Its wheel
job builds and tests repaired CPython 3.11–3.15 wheels (3.11 and 3.15 on pull
requests into main). Set
`RABITQ_TEST_WHEEL=1` after installing a repaired wheel locally to check the
AArch64 extension and bundled OpenMP runtime. AVX backend tests skip on ARM.

#### macOS ARM64

Use a native ARM64 project Python environment. Install CMake, Ninja and the existing
OpenMP dependency (AppleClang does not ship an OpenMP runtime):

```bash
brew install cmake ninja libomp
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DRABITQ_BUILD_TESTS=ON -DRABITQ_BUILD_SAMPLES=OFF \
  -DRABITQ_ENABLE_NATIVE_OPTIMIZATION=OFF \
  -DOpenMP_ROOT="$(brew --prefix libomp)"
cmake --build build --parallel
OMP_NUM_THREADS=2 ctest --no-tests=error --test-dir build --output-on-failure
```

An environment providing `llvm-openmp` can use its prefix as `OpenMP_ROOT` instead.
CMake excludes AVX source files on ARM64. Reference tests run through generic and
NEON kernels; explicit AVX backend tests are guarded or skipped.

For Python source builds, pass `-Ccmake.define.OpenMP_ROOT=<libomp-prefix>` as well
as the native-optimization setting below. Release CI uses native `macos-15` runners,
builds CPython 3.11–3.15 ARM64 wheels (only 3.15 on pull requests into main), bundles
OpenMP with delocate, then installs and
runs the core Python suite for each wheel (excluding the separately tested FAISS
comparison, C++ clustering examples and benchmark-protocol tests). The minimum wheel OS target is macOS 14.
The wheel build compiles Homebrew's OpenMP source with that deployment target via
`scripts/build-macos-openmp.sh`; the runner's prebuilt OpenMP bottle may require a
newer macOS. The installed-wheel check verifies both the extension and bundled
runtime support macOS 14.
Set `RABITQ_TEST_WHEEL=1` when testing a repaired wheel locally to also check its
ARM64 extension and bundled OpenMP loader path.

The combined executable is `build/tests/Release/rabitq_tests.exe` on Windows
and `build/tests/rabitq_tests` on Linux/macOS. To run a subset, add `-R <pattern>` to
the CTest command; keep `--no-tests=error` so a pattern that matches nothing fails.

AVX-512 tests skip when the CPU or OS lacks the required features. Tests using
`/dev/full` skip on Windows; native POSIX path tests compile only on their
applicable platforms. Passing on an AVX2 machine does not verify AVX-512 execution.

#### IVF-SSD

IVF-SSD requires Linux and libaio. Set `TEST_TMPDIR` to a directory that supports
`O_DIRECT`. Tests that need direct I/O skip if it is unavailable. Set
`RABITQ_REQUIRE_DIRECT_IO=1` to make them fail instead.

```bash
sudo apt-get install -y libaio-dev
cmake -S . -B build -DRABITQ_BUILD_TESTS=ON -DRABITQ_BUILD_IVF_SSD=ON -DRABITQ_ENABLE_NATIVE_OPTIMIZATION=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
RABITQ_REQUIRE_DIRECT_IO=1 ctest --no-tests=error --test-dir build -R IvfSsd --output-on-failure
```

## CI coverage

The installed-consumer job runs the full portable Linux Release suite. The Ubuntu
native build runs SIMD, clustering and quick-start smoke tests; Windows, ARM64, and ASan/UBSan
jobs retain their full C++ suites. The sanitizer job uses Debug with
`-O1 -g1 -fno-optimize-sibling-calls`, retaining assertions, source locations,
frame pointers, leak checking, and both ASan/UBSan. Minimal debug information
reduces compilation work while omitting full variable/type information.

The sanitizer job and the weekly Clang ASan/UBSan job also define libstdc++'s
`_GLIBCXX_ASSERTIONS`. With it, `std::vector::operator[]` aborts on an index past `size()`
but within `capacity()`, which ASan does not report; accesses through `data()` or iterators
remain unchecked. To enable it locally with libstdc++, configure with
`-DCMAKE_CXX_FLAGS=-D_GLIBCXX_ASSERTIONS`.

The full suites run up to four tests at a time (three on macOS) with
`OMP_WAIT_POLICY=passive`, so idle OpenMP threads do not take CPU time from other tests.
Tests that expect a compile error depend on the compiler only and run in one job per
compiler: `Installed CMake consumer` (GCC), `Clang 23 (OpenMP ON)`,
`Windows x86-64 (VS 2026)` and `Native Apple Silicon C++`. The other jobs skip them with
`ctest -LE compile-failure`.

The installed-consumer job tests the default build, without IVF-SSD.
The Ubuntu native and Linux ARM64 jobs require the IVF-SSD tests to run without
skips and check the component in their consumer builds. The sanitizer and static
analysis jobs also cover IVF-SSD.

The portable Linux job also reuses its test binary under pinned
[Intel SDE](https://www.intel.com/content/www/us/en/download/684897/intel-software-development-emulator.html)
CPU models: Haswell (`-hsw`, AVX2 only) and Ice Lake (`-icl`, AVX-512 including
VPOPCNTDQ). Kernel reference tests and small clustering/index tests exercise real
runtime dispatch under emulation. `RABITQ_TEST_CPU` checks the emulated features
and prints them; an incorrect CPU model fails instead of silently losing coverage.
IVF emulation uses a 31-to-33-point append/remove/reload case across L2/IP,
sign-only, extra-bit and raw storage, and standard/HACC scans. Full IVF lifecycle
combinations remain in the native Release and sanitizer suites. The job prints
the runner CPU information before applying SDE's emulated CPU models.
These are correctness checks, not hardware performance measurements.

Source-install Python jobs (Linux and Windows, Python 3.11) and repaired-wheel jobs run
the full core Python suite. Large-dimension Python
cases check representative binding/persistence paths; C++ covers each clustering
dimension and storage layout.

## ThreadSanitizer

The [weekly checks](../docs/maintaining.md#weekly-checks) run ThreadSanitizer; pull
requests do not. To check that concurrent const searches of one
HNSW index, SymphonyQG graph or IVF-SSD index do not race, build the tests with
`RABITQ_ENABLE_TSAN=ON` and run the `ConcurrentSearchTest` and IVF-SSD cases:

```bash
cmake -S . -B build-tsan -G Ninja -DCMAKE_CXX_COMPILER=clang++-23 \
  -DCMAKE_BUILD_TYPE=Debug "-DCMAKE_CXX_FLAGS_DEBUG=-O1 -g" \
  -DRABITQ_ENABLE_TSAN=ON -DRABITQ_ENABLE_NATIVE_OPTIMIZATION=OFF \
  -DRABITQ_BUILD_IVF_SSD=ON -DRABITQ_BUILD_TESTS=ON -DRABITQ_BUILD_SAMPLES=OFF
cmake --build build-tsan --parallel --target rabitq_tests
TSAN_OPTIONS=detect_deadlocks=0 ctest --no-tests=error --test-dir build-tsan \
  -R '^ConcurrentSearchTest\.' --output-on-failure
RABITQ_REQUIRE_DIRECT_IO=1 OMP_TOOL_LIBRARIES=/usr/lib/llvm-23/lib/libarcher.so \
  TSAN_OPTIONS=detect_deadlocks=0:ignore_noninstrumented_modules=1 \
  ctest --no-tests=error --test-dir build-tsan -R IvfSsd --output-on-failure
```

The `ConcurrentSearchTest` cases search from several `std::thread`s with one search
thread each, so no OpenMP region runs. The IVF-SSD cases also build and search with
OpenMP. The OpenMP runtime is not instrumented, so without LLVM's Archer tool, which
describes its synchronization, TSan reports false races in the library's own parallel
loops. `OMP_TOOL_LIBRARIES` loads Archer, which `libomp-23-dev` installs; a wrong path
gives no message, but `ARCHER_OPTIONS=verbose=1` prints a line when Archer is active.
`ignore_noninstrumented_modules=1` hides reports from inside the runtime. Build only
`rabitq_tests`: the allocation-failure tests replace `operator new`, which does not link
with TSan. TSan does not see the kernel's writes into read buffers.

`detect_deadlocks=0` turns off lock-order reports:
HNSW insertion takes node mutexes in orders that TSan flags, although the
[insertion-lock protocol](../docs/development/indexes.md#hnsw-insertion-locks) prevents
cycles. Data races are still reported. The option supports only Clang and GCC
and cannot be combined with `RABITQ_ENABLE_SANITIZERS` or the Python bindings.
Concurrent `QGKMeans` assignment also shares one centroid graph between threads and is
not covered here; checking it would need Archer too.

## Python tests

Use an activated [project environment](../.github/CONTRIBUTING.md#python-environment).
Rebuild and install the extension before testing C++ changes. These commands
work in PowerShell and Bash:

```text
python -m pip install ".[test]" -Ccmake.define.RABITQ_ENABLE_NATIVE_OPTIMIZATION=OFF
python -c "import rabitqlib._rabitqlib as ext; print(ext.__file__)"
python -m pytest tests/python -ra -q
```

Confirm the printed extension path belongs to the intended environment. The
suite includes all three indexes, quantization, persistence, and Unicode paths.

The [Python example tests](python/test_examples.py) cover RaBitQKMeans and
QGKMeans clustering, L2/IP indexing, saved cluster files, and queries without
importing FAISS. The [FAISS comparison tests](python/test_compare_with_faiss.py)
cover both clustering methods and skip FAISS-dependent cases when `faiss-cpu`
is absent. CI runs them in the Linux Python 3.11 source-install job, whose result
feeds `Python validation`; wheel tests do not install FAISS.

The [C++ clustering example tests](python/test_cpp_clustering_examples.py) check
saved vectors, exact labels, and compatibility with the C++ index builders.
The Ubuntu C++ job runs them against its sample binaries, with
`RABITQ_REQUIRE_CPP_EXAMPLES=1` so missing executables fail. Wheel jobs exclude
these tests. With both `RABITQ_BUILD_TESTS=ON` and `RABITQ_BUILD_SAMPLES=ON`, the build
also provides `cpp_example_index_check`, which loads each CLI-produced index and
checks its metadata and self-query results without requiring Python bindings.
Locally, build both the examples and this checker first; missing executables otherwise skip.
The same configuration registers the CTest test `QuickStartExample`, which runs
`sample/cpp/quick_start.cpp`, the program that the main README shows.

## Installed CMake package test

After building the library, verify that another project can consume its installed
headers and library. The consumer trains QGKMeans, QGEMeans and RaBitQKMeans and checks
final assignments, distances, and objective against a scalar L2 reference.
Use an absolute path for `<install-prefix>`:

```text
cmake --install build --config Release --prefix "<install-prefix>"
cmake -S tests/consumer -B build-consumer "-DCMAKE_PREFIX_PATH=<install-prefix>"
cmake --build build-consumer --config Release
ctest --no-tests=error --test-dir build-consumer -C Release --output-on-failure
```

On Windows, add `-G "Visual Studio 18 2026" -A x64` to the consumer configure command.

The consumer also checks evaluated compile options for unwanted transitive build
policy. Only OpenMP compiler options, the C++17 requirement, and required MSVC
header definitions are propagated; optimization, native tuning, and warnings
stay private to first-party targets. Sanitized builds additionally propagate
instrumentation and runtime link options: Eigen's public inline allocation code
depends on the sanitizer mode and must stay consistent with the core. Pass
`-DRABITQ_EXPECT_SANITIZERS=ON` when testing such an installation with GCC/Clang.

When CMake finds the installed IVF-SSD component and libaio
(`rabitqlib_ivf_ssd_FOUND`), it builds `ivf_ssd_index_header_boundary`. This
consumer links against `rabitqlib::ivf_ssd` and verifies that `IvfSsdIndex` compiles
when implementation headers and `libaio.h` are unavailable. At run time it builds,
saves, loads and searches an index in a temporary directory that must support `O_DIRECT`.
Pass `-DRABITQ_EXPECT_IVF_SSD=ON` to fail configuration if the component is missing.

Test source-tree consumption through `add_subdirectory` with the same consumer. Native
tuning is off by default under `add_subdirectory`, so this native check opts in:

```text
cmake -S tests/consumer -B build-source-consumer -DCMAKE_BUILD_TYPE=Release -DRABITQ_SOURCE_DIR="<absolute-repository-path>" -DRABITQ_ENABLE_NATIVE_OPTIMIZATION=ON
cmake --build build-source-consumer --config Release
ctest --no-tests=error --test-dir build-source-consumer -C Release --output-on-failure
```

CI checks both source-tree and installed native builds, portable installations,
and an installed sanitizer build. Native tuning defaults to `ON` for first-party
targets only when the library is the top-level project, and to `OFF` under
`add_subdirectory` or FetchContent, and so does `RABITQ_BUILD_SAMPLES`;
`NativeOptimizationDefault` configures the top-level and `add_subdirectory` cases for both,
without building, with the test build's compiler, and checks that a parent's `-ffast-math`
is turned off for the library's core sources. Disabling propagation does not make
an already native-compiled library portable. Consumers choose their own optimization
flags, including for inline code in the public headers.

## Core-only CMake package tests

Configure with `RABITQ_BUILD_INDEX=OFF`, `RABITQ_BUILD_FASTSCAN=OFF` and
`RABITQ_BUILD_TESTS=ON` to run core references without batch-scoring or index sources.
Enable FastScan with indexes disabled to add the batch-scoring references. The full configuration
continues to run all tests, including index, clustering, persistence and allocation failures.

The external consumer runner copies its CMake project and the standalone core example
to separate working directories, then tests both core and FastScan with
`add_subdirectory`, local-source `FetchContent`, and relocated installed packages.
By default it runs references once in the FastScan producer, which includes the
core suite. A core-only partition runs its own core references. Pass absolute paths:

```text
cmake -DRABITQ_SOURCE_DIR=<checkout> -DWORK_DIR=<external-working-directory> -P tests/core_consumer/run.cmake
```

Use `-DRABITQ_RUN_REFERENCE_TESTS=OFF` for integration-only checks when references
have already run in the matching full build. CI uses this for OpenMP ON; OpenMP OFF
keeps one combined reference run per compiler/platform. Pass
`-DRABITQ_INTEGRATIONS=PACKAGE` to test only the relocated installed package when
another job owns the `add_subdirectory` and FetchContent integrations; the default
`ALL` runs all three. Consumer tests and header/symbol checks always remain enabled.
Invalid-configuration checks and the core benchmark run when the selected components
include core; `-DRABITQ_COMPONENT=fastscan` skips them.

On macOS, also pass `-DOpenMP_ROOT=<OpenMP-prefix>`. On Windows, set
`CMAKE_GENERATOR=Visual Studio 18 2026` and `CMAKE_GENERATOR_PLATFORM=x64` in the
environment. The runner builds Release with four jobs and disables native tuning.
It compiles module headers with higher-module headers deliberately made unavailable,
checks that retired targets and disabled component headers are absent, and compiles every
installed first-party header independently. It checks actual compilation
units with generators supporting compilation databases,
and both archive and executable symbols when a non-MSVC `nm` is available. It also
checks that core-only Python, indexes without FastScan, and missing required
FastScan/index components fail configuration.
CI runs this workflow on Linux x86-64, Linux ARM64, macOS ARM64 and Windows x86-64.

Core and FastScan consumption must also work from a full installation; the standalone
`sample/cpp/core` and `sample/cpp/fastscan` projects test their respective targets. The original
`tests/consumer` exercises `rabitqlib::index` and checks that the public index headers compile
with implementation and vendored headers (including hnswlib) deliberately unavailable and index
value types compile with Eigen deliberately unavailable. `min_max_macros` compiles the public
headers after defining function-like `min` and `max` macros, as `<windows.h>` does. Against an
installation, the project also fails when a header that is private since 0.10 or the vendored
hnswlib is installed, or a license of the library or its bundled code is not;
`tests/core_consumer` checks the licenses of core and FastScan installations.
`hnswlib_interposition` defines a function of upstream hnswlib's namespace
in the program and fails if HNSW routing calls it instead of the library's renamed copy;
with a non-MSVC `nm`, `IndexVendoredSymbols` in the main suite also requires that
`librabitq_index.a` has no symbol under `hnswlib` (`IvfSsdVendoredSymbols` checks
`librabitq_ivf_ssd.a`), and `CoreVendoredSymbols` that the core
sources compiling Eigen under a private namespace reference nothing under `Eigen`. Numerical consumers forbid the removed
`defines.hpp`.
All FastScan batch layout/encoding coverage lives under `unit/rabitqlib/fastscan/`;
index ID and nearest-neighbor helper coverage lives under `unit/rabitqlib/index/`.
`unit/rabitqlib/utils/` also tests private index headers: the search buffer
(`buffer_test.cpp`), the visited sets (`visited_set_test.cpp`) and HNSW's NEON search
(`neon_hnsw_test.cpp`).
`CoreModuleBoundary` also rejects format-specific declarations/constants in core and
numerical utilities, complementing include-path and symbol checks. For the templates
that the library compiles for fixed types (`utils/space.hpp`, `utils/input_checks.hpp`,
`detail::random_gaussian_matrix`, `core/detail/rabitq_impl.hpp`, `core/encoder.hpp`,
`SplitSingleQuery`, `choose_rotator` and `MatrixRotator`),
`core_consumer/template_types.cpp` compiles every accepted type and links into
`rabitq_tests`, so each needs a definition in the library, and each
`CoreTemplateTypeSets.<case>` test builds one rejected type and expects its `static_assert`
message. `core_consumer/fastscan_template_types.cpp` and the
`FastScanTemplateTypeSets.<case>` tests do the same for `Lut`, `BatchQuery`,
`SplitBatchQuery`, `fastscan::pack_lut`, `qg_batch_estdist`, `quant::quantize_one_batch`
and `quant::quantize_qg_batch`.
`core_consumer/rotator_subclass.cpp` builds the same way: each
`CoreRotatorSubclass.<case>` test derives a class from `Rotator` and constructs it, or
derives from a library rotator, and expects the compiler to reject it.
These tests carry the CTest label `compile-failure`. `CompileFailureBuild` compiles all
of their targets once and each test then checks the output of its own target
(`core_consumer/compile_failures.cmake`); selecting one of them with `ctest -R` runs the
build too. The core/FastScan consumer script leaves them to the main test suite.
Frozen persistence fixture tooling
still targets its pinned historical release and is not migrated to current targets.

## Stable core API conformance and allocations

Run the external consumer workflow with `-DRABITQ_USE_OPENMP=OFF` to additionally
forbid OpenMP package discovery, poison `omp.h` in consumer include paths and check
for runtime symbols/compiler flags. The default ON workflow is also retained. Both
variants compile and execute the installed standalone core benchmark smoke tests.
CI covers both choices on its existing platform matrix; local results do not imply
that remote jobs have already passed.

The normal suite includes `CoreApiTest.*`, the frozen `CoreApiV1Consumer`, and separate
`core_api_no_alloc_dispatch` / `core_api_no_alloc_scalar` processes. The latter force
and count cold-call encoding, layout conversion, query preparation and estimation;
Linux additionally wraps malloc/calloc/realloc/aligned allocation. The scalar process
substitutes CPU predicates so the exact event heap cannot be skipped by SIMD success.

The external module runner also builds the unchanged v1 consumer for each integration
method. Its stable header is tested with Eigen and record-layout headers deliberately
unavailable. The suite is independent of ANN targets and remains enabled in pure core.
See [the fixture policy](fixtures/core_api_v1/README.md).

## Test structure

- `unit/`: C++ index, quantization, FastScan, clustering and utility tests
- `common/`: shared C++ test utilities; use `rabitq_test::TempFile` for files a test
  writes so they are removed even after a failed assertion
- `allocation/`, `dispatch/`, `failures/`, `integration/`: separate C++ executables for
  no-allocation, dispatch/static-initialization, allocation- and write-failure and
  CLI-index checks
- `fixtures/`: frozen core API and persistence compatibility fixtures
- `python/`: Python binding tests and persistence fixtures; `python/typing/` holds the
  public-API file the mypy and Pyright tests check
- `test_mypy.py`, `test_pyright.py`: static type checks of the installed package
- `consumer/`: installed CMake package test
- `core_consumer/`: external core/FastScan consumer runner and the core static-initialization test

CMake discovers `*_test.cpp` under `unit/` and registers the allocation, dispatch and
failure executables explicitly; `integration/cpp_example_index_check` is built with the
samples for the Python clustering-example tests. Python and consumer tests run
separately using the commands above.

## Coverage ownership and test size

C++ reference tests own exhaustive bit-width, SIMD, packing, rounding and algorithm
boundary matrices. Python tests own NumPy conversions, argument/default forwarding,
returned arrays, GIL/access guards and representative end-to-end index operations.
Keep a Python construction/search/persistence case for every exported storage width and
both metrics, but do not cross every width with every original dimension and initializer.

`test_portable_indexes.py` separates supported storage from representative padded-domain
boundaries. IVF-RaBitQ mutation/batching/routing matrices use sign-only, extra-bit and raw-vector
storage; full width coverage remains in the corresponding C++ reference tests. The
SymphonyQG batch test compares single-query and batched `search` across a save/load round
trip on one build per storage/metric pair, including strided/empty queries and bitwise
distance equality.

Do not trim frozen compatibility fixtures, independent numerical oracles, failure
injection or concurrency tests just because their inputs resemble another test's inputs.
Preserve public wrapper calls when consolidating lower-level tests; a backend-only test
does not validate wrapper dispatch. Parameter combinations should correspond to a distinct
branch or regression, not multiply unrelated axes by default. Keep the existing CI entry
points and platform-specific checks.

## Initialization and construction-failure regressions

`CoreStaticInitialization` calls the stable core API from a namespace-scope
initializer before `main()`. It also runs in the external numerical consumer
workflow. `ModulesStaticInitialization` covers the enabled FastScan/index dispatch
entry points and the float-to-uint8 distance kernel in the same setting.

`construction_failure_test` isolates allocation replacement from the normal suite.
It checks OpenMP construction errors with one/four requested threads and, on Linux,
wraps C allocations to sweep HNSW-RaBitQ constructor failures and verify ownership. Run
these under ASan/UBSan as well as Release; do not disable allocator-mismatch checking.
`compact_codes_failure_test` covers cold scratch allocation and growth failures in
serial and OpenMP encoding, including the public FastScan batch entry points.
`ivf_ssd_failure_test` replaces `operator new` and wraps `pwrite`, `fstatvfs`,
`io_setup` and `io_destroy` for the whole process. It injects one failure at a time
during the first `add` (flat and IRQ routing), a later in-memory `add` and the `.ssd`
writes of a budgeted `save`. It checks the index state after each failure and compares
the files after a retry with those from a clean build. It also simulates a lack of disk
space and the system limit on AIO contexts.

## Python editor support

Wheels include type stubs and `py.typed`; select the installed environment in your editor.
Keep [public declarations](../python_bindings/__init__.pyi) (and
[`quant.pyi`](../python_bindings/quant.pyi) for `rabitqlib.quant`) and runtime docstrings in sync,
following the [numpydoc style](https://numpydoc.readthedocs.io/en/latest/format.html).
Array shapes and value ranges remain runtime checks.

After rebuilding and installing with the `test` extra, run:

```bash
python -m pytest tests/python/test_editor_support.py tests/python/test_quant_editor_support.py tests/test_mypy.py -q
```

The suite checks installed declarations, signatures, documentation, examples, and
runtime metadata on every wheel. Strict mypy valid/invalid-call checks live in
`tests/test_mypy.py`, run for every Linux source install and for each Linux x86-64
wheel ABI that CI builds (3.11 and 3.15 on pull requests into main). Other wheel platforms
do not repeat static analysis. CI requires mypy for these selected checks; missing mypy fails the test. Keep its pins in the
`test` extra and Linux x86-64 wheel override synchronized.
Benchmark protocol tests run in Python quality CI, separately from wheel tests.

CI also checks the public type examples and test code with Pyright. With Node 24
and the `test,typing` extras installed in the same environment, run:

```bash
python -m pytest tests/test_pyright.py -q
```

This requires clean diagnostics and verifies that every intentional invalid call
is rejected. Pyright is not required for the platform wheel test suite.
