# Development reference

Start with [Contributing to RaBitQ](../.github/CONTRIBUTING.md) for setup and your first PR.
Read the sections relevant to your change; this reference is not a checklist to run in full.
Required checks by change type live in [AGENTS.md](../AGENTS.md#verification-by-change-type).
For multi-step agent work, use the optional [task workflow and templates](agent-workflow/README.md)
for goals, execution records, handoffs, and independent review.
Run commands from the repository root in your activated
[project environment](../.github/CONTRIBUTING.md#python-environment), after installing
the [source-build prerequisites](../.github/CONTRIBUTING.md#setup-for-code-changes).
Refresh APT package lists with `sudo apt-get update` before installing tools.

## Overview

### Find the relevant workflow

| Task | Start here |
| --- | --- |
| Set up development tools | [Compiler and tool versions](#compiler-and-tool-versions) |
| Format or lint changes | [C++](#c-formatting), [Python](#python-formatting-and-linting), [shell scripts](#shell-scripts), [static analysis](#static-analysis) |
| Change module boundaries or the stable API | [Module build boundaries](#module-build-boundaries), [stable core API](#stable-core-api-changes) |
| Change numerical kernels or layouts | [SIMD recipe](#add-or-change-a-simd-kernel), [quantization and packing](#change-quantization-or-packing), [dimensions](#rotation-and-padded-dimensions), [dispatch reference](#dispatch-conventions-and-coverage) |
| Change index or Python APIs | [Index API](#change-an-index-api), [Python bindings and type checks](#change-python-bindings) |
| Change persistence or object state | [Persistence](#change-persistence), [validation and ownership](#validation-ownership-and-numerical-preparation), [exception safety](#exception-safe-state-updates) |
| Check naming conventions | [Indexes](#index-variable-names), [numerical modules](#numerical-module-variable-names) |
| Evaluate performance or prepare a release | [Performance and compatibility](#performance-and-compatibility), [downstream checks](#downstream-compatibility-validation) |

For the required checks by change type, see the
[verification matrix](../AGENTS.md#verification-by-change-type).

### Project and code map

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
| `src/utils/` | Generic CPU feature detection, thread-count resolution, and the compiled bodies of `utils/space.hpp`, `warmup_space.hpp` and `input_checks.hpp` |
| `include/rabitqlib/utils/` | Shared allocation, I/O and numerical helpers; index visited sets live in `src/index/` |
| `python_bindings/` | pybind11 extension: the module entry point with `FormatError` and the thread-count helpers, which registers the other parts (`rabitq_bindings.cpp`), the supported index classes (`ivf_bindings.cpp`, `hnsw_bindings.cpp`, `symqg_bindings.cpp`), the native k-means classes (`kmeans_bindings.cpp`), the clustering wrappers in `__init__.py`, type stubs (`__init__.pyi`, `quant.pyi`) and the provisional `rabitqlib.quant` module (`quant_bindings.cpp`, `quant.py`) |
| `sample/cpp/`, `sample/python/` | Usage examples |
| `benchmarks/` | ANN and k-means benchmark workflows (Python), the standalone core benchmark (`core/`) and the component hot-path benchmarks (`hotpaths/`); see `benchmarks/README.md` |
| `tests/` | C++ reference/unit tests (`unit/`), Python tests (`python/`), frozen fixtures (`fixtures/`), and consumer, dispatch, failure and allocation tests; see [Test structure](../tests/README.md#test-structure) |
| `docs/docs/` | MkDocs site sources |
| `docs/python_api.py` | MkDocs hook that renders `python_bindings/*.pyi` as the Python API reference (`docs/docs/api/`) without importing the package; it fails when a public name has no entry there |
| `docs/maintaining.md` | CI routing, required checks, pull request labels and releases |
| `cmake/` | The installed package configuration template (`rabitqlibConfig.cmake.in`), OpenMP discovery (`rabitqOpenMP.cmake`) and libaio discovery (`rabitqLibaio.cmake`) |
| `scripts/`, `.github/` | Format and analysis scripts, and the [consumer ISA probe](#consumer-isa-probe)'s probe list, allowlists and checker (`scripts/consumer_isa/`); CI workflows, actions and automation scripts (see `docs/maintaining.md`) |

## Development checks

### Compiler and tool versions

Library builds require C++17; the LLVM 23 development tools below do not impose a
Clang 23 minimum on downstream users. CMake respects the caller's compiler choice.
OpenMP is required for ANN indexes and Python bindings, and optional for core/FastScan.

Linux CI explicitly builds and tests with Clang 23, including installed consumers
and OpenMP ON/OFF numerical builds, alongside the existing GCC jobs. Native ARM64,
AppleClang and MSVC checks remain separate. Older GCC/Clang minimum versions have
not yet been established by a dedicated compatibility matrix.

Formatting and static analysis use LLVM 23 as the shared local/CI baseline. Keep
this major version fixed rather than following unversioned distribution defaults.
The LLVM APT release branch supplies updated builds within that major version;
CI prints the exact tool versions, rather than promising a fixed patch build.
Upgrading them requires reviewing format differences and diagnostics together with
the scripts and CI configuration. The Ubuntu CI setup lives in
[setup-clang](../.github/actions/setup-clang/action.yml).

### C++ formatting

RaBitQ uses the repository's `.clang-format` configuration and clang-format
23. After enabling the [LLVM 23 package repository](https://apt.llvm.org/)
for your distribution, install that version on Ubuntu or Debian with:

```bash
sudo apt-get install clang-format-23
```

Format all project-maintained C and C++ files:

```bash
./scripts/apply-format.sh
```

Verify formatting without changing files:

```bash
./scripts/check-format.sh
```

The scripts intentionally exclude vendored code in `include/rabitqlib/third/`
and the frozen compatibility fixture `tests/fixtures/core_api_v1/consumer.cpp`.
To use a nonstandard executable name, set `CLANG_FORMAT`; it must still identify
itself as clang-format 23. On macOS, use Bash 4.4+ on PATH for the shell wrappers.

clangd embeds its own formatter, so use clangd 23 in editors such as VS Code
if format-on-save must exactly match CI. If another clangd version is required,
disable format-on-save and run the repository scripts before submitting.

To format only lines changed in the staged files, use:

```bash
./scripts/format-changed.sh --staged
```

The complete-file formatter remains useful before the initial formatting pass
or after changing `.clang-format`; CI always checks complete files.

### Python formatting and linting

Python sources, examples, and tests use Ruff 0.16.1:

```bash
python -m pip install "ruff==0.16.1"
./scripts/check-python.sh
```

To apply Python formatting and safe automatic lint fixes before running the
check:

```bash
ruff check --fix python_bindings sample/python tests/python tests/test_mypy.py tests/test_pyright.py benchmarks scripts docs/python_api.py
ruff format python_bindings sample/python tests/python tests/test_mypy.py tests/test_pyright.py benchmarks scripts docs/python_api.py
```

`check-python.sh` does not cover the CI automation in `.github/scripts`. CI also
formats, lints and unit-tests those scripts; after changing them, run the commands in
[the maintainer reference](maintaining.md#publishing-a-release).

### Shell scripts

Run ShellCheck after changing a contributor or automation script:

```bash
sudo apt-get install shellcheck
shellcheck scripts/*.sh sample/run_cpp.sh sample/run_python.sh
```

This matches CI's script set. Also pass any changed shell scripts outside
`scripts/` to `shellcheck` explicitly.

### ISA symbol check

Sources compiled with ISA flags must not emit a weak function that a generic source also
emits with different code: the linker keeps one copy for every caller, so generic code
could execute AVX instructions. CI runs the check on portable Release builds with GCC and
Clang:

```bash
./scripts/check-isa-symbols.sh build-tidy      # any CMake build directory
```

It recompiles the library sources from `compile_commands.json` with that build's flags
(extra arguments such as `-O1` are appended) and fails when copies of a weak function
differ between ISA flag sets. CI checks the Release (`-O3`) configuration; with GCC 14
the check also passes at `-O1` and `-O2 -g`, which is what the sanitizer and
RelWithDebInfo configurations compile. Debug (`-O0`) is not clean: it emits
standard-library helpers (`std::min`, `std::round`, `std::fill`) and small
first-party inline functions (for example `SearchBuffer` and query accessors) per
source. The FastScan
estimator correction is written as plain loops rather than Eigen expressions so that no
ISA source instantiates a shared Eigen helper; keep it that way, since a static library
only hides such sharing while its generic objects precede the ISA objects. The script
only sees `src/`, needs GNU binutils, and does not cover MSVC or ARM-only builds.

### Consumer ISA probe

The same weak-copy problem reaches consumers: a program that includes installed headers in
files compiled with different ISA flags gets one copy of each inline function per file, and
the linker keeps one of them for every caller, including calls from the static library
itself ([C++ integration](docs/cpp_integration.md#choose-a-component)). This check covers
that side. Since 0.10 no function it covers diverges, and the allowlists below must stay
empty:

```bash
./scripts/check-consumer-isa.sh [WORK_DIR]           # compare with the allowlists
./scripts/check-consumer-isa.sh --update [WORK_DIR]  # rewrite them (toolchain changes)
./scripts/check-consumer-isa.sh --compiler gcc [WORK_DIR]  # one compiler's half
./scripts/check-consumer-isa.sh --update-from DIR    # rewrite them from a run's lists
```

It needs GCC 14, Clang 23 with OpenMP, `llvm-objdump` and `llvm-cxxfilt` from LLVM 23, CMake
and GNU objdump. It covers IVF-SSD where libaio is installed, as in CI.
The defaults are `g++-14`, `clang++-23`, `llvm-objdump-23` and
`llvm-cxxfilt-23`; `CONSUMER_ISA_GCC`, `CONSUMER_ISA_CLANG`, `CONSUMER_ISA_OBJDUMP` and
`CONSUMER_ISA_CXXFILT` select other executables. The script configures portable
(`RABITQ_ENABLE_NATIVE_OPTIMIZATION=OFF`) Release builds with both compilers in `WORK_DIR`
(a temporary directory by default), installs the GCC build there, and compiles each unit
below twice, for the x86-64 baseline and with `-mavx512f -mavx512bw -mavx512dq -mavx512vl
-mavx2 -mfma`:

- **Consumer units**, against the installed headers: the probes in
  `scripts/consumer_isa/probes.py`, each calling or instantiating one public inline function
  or template, at `-O2` with assertions enabled, which keeps their count comparable across
  revisions, and per OpenMP group one unit generated from the installed header list, so
  every installed header, detail headers included, is compiled. These two units use `-O3`,
  the CMake Release default, because GCC's `-O2` leaves most loops with a run-time trip
  count scalar; GCC also gets `-fkeep-inline-functions` there, so every inline non-template
  function is emitted even if nothing calls it.
- **Library sources**: every source compiled without ISA flags is compiled again with the
  build's own flags (the copy in the static archive) and with the AVX-512 flags appended
  (the copy a consumer file making the same instantiation emits), so the inline functions
  and template instantiations the library emits out of line need no list.

A copy of a weak function includes the local functions its code reaches (GCC clones and
`.cold` parts, OpenMP bodies, `static` helpers), since the linker keeps them with whichever
copy it picks, and copies from different units of one compiler are compared with each other.
A function fails when an AVX-512 copy contains zmm, an opmask register, any EVEX-encoded
instruction or a VEX-encoded ymm instruction and a baseline copy contains none. Copies that
differ only in VEX-encoded scalar or xmm instructions (including FMA and AVX2) are accepted,
which is why programs that mix ISA flags need a CPU with those extensions (see the C++
integration page). At `-O0` compilers emit every inline function, and every special member
defined in a class or left implicit, in each file that uses it. For the library's own
functions and classes those copies too differ only in VEX-encoded scalar and xmm
instructions, which the same CPU requirement covers; this was measured for the current
classes with GCC 14 and Clang 23, and CI does not check it (a member such as a
zero-initialized `float` array makes GCC's AVX-512 copy store with zmm). Vendored Eigen goes
further: at `-O0` its copies call helpers named after the vector width, so a file compiled
for the baseline can run AVX-512 code through them.
Functions defined in installed headers count, including vendored Eigen
where a probe or library source emits it. Functions of the C++ standard
library (`std::`, `__gnu_cxx::`, also when instantiated over library types or lambdas) and
of the global namespace do not, nor do functions from private `src/` headers or from
namespaces only library sources create (the renamed Eigen of the matrix backends,
`src/core/rotator.cpp`, `src/core/rabitq_impl.cpp` and `src/utils/space.cpp`, and the vendored
hnswlib, which `src/index/ivf/hnswlib.hpp` renames), nor vendored functions that only the
generated header units emit.

`--compiler gcc` or `--compiler clang` runs one compiler's half, as each CI job does. It
needs only that compiler besides the tools, builds and installs with it, compares only its
entries and checks only its version; with `--update` it rewrites only its entries and
version. Copies of different compilers are never compared with each other, so the two
halves together find what a full run finds. The Eigen include check below uses GCC's
preprocessor and belongs to GCC's half.

`scripts/consumer_isa/isa_allowlist.txt` holds entries as `<compiler><TAB><demangled
symbol>` and the toolchain line described below. It must stay empty, and
`scripts/consumer_isa/test_check.py` fails on any entry. A divergent function is therefore a
failure to fix, not to list: move the code into a compiled source, or compile vendored code
under a private namespace as the files above do. A stale entry fails too. The script also
lists the installed non-detail headers whose include closure reaches `rabitqlib/third/Eigen`
and compares them with `eigen_allowlist.txt` the same way; it must stay empty too (the
vendored Eigen stays installed). `WORK_DIR/report.json` records which units found each entry, and
`WORK_DIR` also receives the lists this run found; without a `WORK_DIR` argument the
temporary directory is kept when the check fails.

CI runs the check when `include/`, `src/`, the root `CMakeLists.txt`, `cmake/`,
`.github/workflows/test.yaml` or the checker change, as
one job per compiler, `Consumer ISA probe (gcc)` and `Consumer ISA probe (clang)`: compiling
takes most of the time on a four-core runner. `Consumer ISA probe`, a required check on
`main`, [summarizes them](maintaining.md#matrix-summary-checks). Each job uploads its `WORK_DIR`'s
lists and report, as the artifact `consumer-isa-lists-gcc` or `consumer-isa-lists-clang`,
whether it passes or fails. The CI toolchain is
the reference: `g++-14` of the Ubuntu 24.04 runner image and the official
`LLVM-23.1.6-Linux-X64.tar.xz` release, fixed by URL and SHA-256 in
`.github/workflows/test.yaml`, for Clang, `llvm-objdump` and `llvm-cxxfilt`; both jobs use
these two tools, and cache the files unpacked from the release under its SHA-256. Other compiler
releases inline and vectorize differently, so the lists record the toolchain they come from
(`# toolchain:` in `isa_allowlist.txt`), and the check starts by comparing the exact GCC and
Clang versions with it. On a mismatch it reports the difference and fails; with
`--allow-toolchain-mismatch` it runs anyway, and the result is only a reference, since CI
decides. GCC 14.3, for example, has reported an entry that GCC 14.2 does not. A run with
`--compiler` compares only that compiler's version: GCC's half does not check which LLVM
release its disassembler comes from, nor Clang's half the GCC whose libstdc++ it compiles
against.

To update the allowlists from a CI run (after a toolchain change, or to see what a failing
run found), download the artifacts of both jobs and apply them:

```bash
lists="$(mktemp -d)"
gh run download RUN_ID --pattern 'consumer-isa-lists-*' --dir "$lists"
./scripts/check-consumer-isa.sh --update-from "$lists/consumer-isa-lists-gcc" \
    --update-from "$lists/consumer-isa-lists-clang"
```

An artifact's `isa_allowlist.txt` holds one compiler's entries and names that compiler in
its `# toolchain:` line. `--update-from` replaces that compiler's entries and version in the
committed list and keeps the other compiler's, so applying one artifact is enough when only
its job failed; do not copy the file over the committed one. The GCC artifact also carries
`eigen_allowlist.txt`, which replaces the committed one. Review the diff and commit it in
the pull request whose run produced the artifacts. With the lists empty, the only change such
a commit may make is the `# toolchain:` line: a divergence the run found is fixed in the code
first, never applied to the list.

Each job's report counts the probe targets whose own code diverges for its compiler
(`probe-list metric`). A target both compilers report counts once in the total:

```bash
jq -s 'map(.targets | keys) | add | unique | length' \
    "$lists/consumer-isa-lists-gcc/report.json" "$lists/consumer-isa-lists-clang/report.json"
```

To move to new compiler releases (a runner image with another GCC 14 patch release fails
GCC's job the same way):

1. Change the LLVM release URL and SHA-256 in the `consumer-isa` job, or let the new
   runner image supply the new `g++-14`. The cache key of the unpacked LLVM files follows
   the SHA-256. It ends in a number: raise that number when the files unpacked from the
   release change and the release does not, or the jobs restore the old files.
2. Push. The job of the changed compiler reports the toolchain mismatch, fails without
   comparing, and uploads the lists the new toolchain produced. The other job checks only
   its own compiler's version, but a new LLVM release changes the disassembler of GCC's
   job and a new GCC changes the libstdc++ headers of Clang's, so that job may fail with
   ordinary differences.
3. Fix every divergence the new toolchain reports in the code, in the same pull request,
   until the jobs fail only on the toolchain mismatch. Then apply the artifacts with
   `--update-from`, which records the new versions, and commit the result: only the
   `# toolchain:` line may change.

Not covered: templates that the library does not emit out of line and no probe calls, such
as consumer-only instantiations (add a probe for a new public template); inline
non-template functions under Clang unless a probe or library source emits them (Clang has no
`-fkeep-inline-functions`); local functions reached only through function pointers stored in
data, such as dispatch tables; other ISA pairs (AVX2 against baseline), other optimization
levels for the probes, LTO and `-ffast-math`; `-O0` consumers (see above) and library
sources below `-O3`, where weak Eigen copies stay out of line that `-O3` inlines (with GCC,
`src/core/encoder.cpp` at `-O1` and `-O2`, and at `-O0` also `src/core/api.cpp`; both include
Eigen under its own name); a program that pairs
GCC-compiled consumer files with a Clang-built library or the reverse (each compiler's copies
are only compared with its own); the library's OpenMP OFF configuration
(library sources use OpenMP ON; the core probes use OFF); MSVC and ARM.

### Static analysis

clang-tidy performs semantic checks and is kept separate from clang-format.
The required baseline contains focused correctness, portability, and
performance checks. Install the pinned analyzer and the dependencies needed to
configure the library, its IVF-SSD component and the Python bindings. After enabling the
LLVM 23 package repository (see [C++ formatting](#c-formatting)), run:

```bash
sudo apt-get install clang-23 clang-tidy-23 libomp-23-dev cmake ninja-build libaio-dev
python -m pip install "numpy>=1.23" "pybind11>=2.12"
```

Apple SDKs newer than clang-tidy 23 may require a matching newer analyzer; set
`RUN_CLANG_TIDY` to its runner and report that version separately from the Linux
clang-tidy 23 baseline.

Then configure the same core library and Python binding targets analyzed by CI
and run the check with the same compiler used by CMake:

```bash
export pybind11_DIR="$(python -m pybind11 --cmakedir)"
cmake -S . -B build-tidy -G Ninja \
    -DCMAKE_CXX_COMPILER=clang++-23 \
    -DPython_EXECUTABLE="$(python -c 'import sys; print(sys.executable)')" \
    -DRABITQ_BUILD_SAMPLES=OFF \
    -DRABITQ_BUILD_TESTS=OFF \
    -DRABITQ_BUILD_PYTHON_BINDINGS=ON \
    -DRABITQ_BUILD_IVF_SSD=ON \
    -DRABITQ_ENABLE_NATIVE_OPTIMIZATION=OFF \
    -DCMAKE_BUILD_TYPE=Release \
    -Dpybind11_DIR="$pybind11_DIR"
CXX=clang++-23 ./scripts/check-tidy.sh build-tidy
```

Use a fresh build directory when changing compilers. `CMAKE_CXX_COMPILER`
selects the compiler explicitly; `CXX` on the check command must match it.
Other supported compilers can still build the library; this command selects the
development analysis baseline only.

The wrapper supplies clang-tidy with that compiler's standard-library include
paths and reports diagnostics only for first-party files. Vendored Eigen and
hnswlib are excluded: `rabitqlib/third/` includes are marked as system headers
for analysis, including nested headers. The header filter alone is insufficient
for analyzer reports whose call path includes first-party code. This does not
change production compiler flags. New checks should be added incrementally after
their existing first-party findings are fixed.

Focused clang-tidy checks on affected code are sufficient during iteration.
For core library or binding changes, run the full check above before merging.
Tests and examples are intentionally excluded from CI clang-tidy; use focused
local analysis for substantial changes to their logic. Report whether validation
was focused or complete.

#### Include dependency reports

The optional include dependency check uses clang-tidy's
`misc-include-cleaner` to report missing and unused includes. Run it locally when
reviewing include changes. Use LLVM 23 to match the script's default analyzer
and the shared development baseline. After enabling
[LLVM's APT repository](https://apt.llvm.org/) for your distribution, install
the matching compiler, analysis and OpenMP packages:

```bash
sudo apt-get update
sudo apt-get install clang-23 clang-tidy-23 libomp-23-dev cmake ninja-build
export CLANG_TIDY=clang-tidy-23
export CXX=clang++-23
```

Configure and run the same check locally (use a fresh build directory when
changing compilers). Clang needs its matching OpenMP development package;
for LLVM 23, that is `libomp-23-dev`. An older installed
`libomp-dev` alone may not be found by Clang 23:

```bash
cmake -S . -B build-includes -G Ninja \
  -DCMAKE_CXX_COMPILER="${CXX:-clang++-23}" \
  -DPython_EXECUTABLE="$(python -c 'import sys; print(sys.executable)')" \
  -Dpybind11_DIR="$(python -m pybind11 --cmakedir)" \
  -DRABITQ_BUILD_SAMPLES=ON \
  -DRABITQ_BUILD_TESTS=ON \
  -DRABITQ_BUILD_BENCHMARKS=ON \
  -DRABITQ_BUILD_PYTHON_BINDINGS=ON \
  -DRABITQ_ENABLE_NATIVE_OPTIMIZATION=OFF \
  -DCMAKE_BUILD_TYPE=Release
./scripts/check-includes.sh build-includes
```

The script checks every configured first-party source, including bindings, samples,
tests and benchmarks. Disable optional targets above for a smaller check; skipped
files are listed explicitly. Installed-package consumers and the historical fixture
generator have separate build configurations and must be checked in those contexts.
The historical generator requires the pinned release headers described in
[its README](../tests/fixtures/persistence/README.md).

Headers are checked as main files with `-x c++-header`, preserving `#pragma once`
for mutually including headers. Include Cleaner does not report findings in included
headers, so a source-only pass is insufficient. Public headers inherit configured
component flags; numerical headers also run with OpenMP disabled. Private headers
inherit the flags of their configured source consumers through local includes,
covering the enabled ISA variants without maintaining a second backend list.
Run a separate AArch64 compilation database to cover NEON; an x86 check lists those
files as skipped. New untracked files are included, and tracked files deleted from
the working tree are skipped. `INCLUDE_JOBS` controls parallelism (default: 2), and
`PYTHON` can select the existing project interpreter for the driver.

Vendored files are excluded. The check ignores suggestions to include Eigen/hnswlib
implementation headers behind their public entry points, and pybind11's internal
`detail/common.h` behind `PYBIND11_MODULE`. These vendor headers lack the export
annotations needed by Include Cleaner. First-party export annotations describe
intentional API re-exports; `keep` annotations retain configuration-only includes
and explicit header-compilation tests. Neither is a general unused-include waiver.

The script fails for include findings, duplicate includes or analyzer errors and
does not modify files. Review suggestions across supported configurations before
applying them. Preserve public re-exports, frozen source consumers and conditional
includes. Format changes and rebuild/test affected targets after fixes. Findings can
vary between LLVM releases; this check is independent of the general clang-tidy job.

#### Focused static analysis

Use a temporary subset of the compilation database with the same wrapper to
retain its compiler include paths and vendored-header exclusions. After the
[static-analysis configuration](#static-analysis) (which creates `build-tidy`),
run this example from the repository root using the
existing project Python environment:

```bash
CXX=clang++-23 python - <<'PY'
import json
from pathlib import Path
import subprocess
import tempfile

selected = {Path("src/utils/cpu_features.cpp").resolve()}
database = json.loads(Path("build-tidy/compile_commands.json").read_text())
entries = [
    entry for entry in database
    if (Path(entry["directory"]) / entry["file"]).resolve() in selected
]
found = {(Path(entry["directory"]) / entry["file"]).resolve() for entry in entries}
if found != selected:
    raise SystemExit("Selected files are missing from the compilation database")
with tempfile.TemporaryDirectory(prefix="rabitq-tidy-") as subset:
    Path(subset, "compile_commands.json").write_text(json.dumps(entries))
    subprocess.run(["./scripts/check-tidy.sh", subset], check=True)
PY
```

Replace `selected` with the affected `.cpp` paths. For a changed header, select
translation units that include it directly or transitively, covering affected
template instantiations and ISA variants. Configure any required test/sample
targets first if they are absent from the database. Do not analyze a header as
a standalone translation unit. If the consumer set is unclear, run the full
check. Replace `CXX=clang++-23` in the example if you configured with another compiler.
The wrapper's success message covers only the selected database entries in this
mode; it does not mean the full pre-merge check passed.

## Implementation recipes

### Validation, ownership, and numerical preparation

Keep validation at the public operation boundary and reuse only invariants established
for that operation. Buffer contents and per-record factors may change between calls:
validate them again even when reusing a query or workspace.

**Index inputs**

Every index entry point that accepts float data, centroids or queries calls
`check_coordinates` from `utils/input_checks.hpp` after its shape checks and before
mutating state: non-finite values and magnitudes above the clustering bound raise
`std::invalid_argument`. The core `quantize_*` encoders and `Lut` rely on that (the
LUT additionally rejects non-finite rotated queries) because quantization converts
floats to integers, which is undefined for NaN. Keep the check at the boundary rather
than inside per-vector kernels. IVF and HNSW `train` are the exception: they pass
training data only to k-means, which applies the same rule and bound in parallel
before using it, so they skip the serial pass; `set_centroids` still checks the
trained centroids. Cosine `train` keeps the serial check, because it normalizes the
data before k-means sees it.

**Python conversion**

`ensure_*` returns a normalized NumPy owner retained across GIL release;
`checked_cluster_ids` validates every ID while making the owned PID copy required by
builders.

Native calls borrow those arrays only within their established lifetime.

**Stable core v1**

Callers own codes, factors, queries and workspace; each operation checks its buffers and
ranges.

Prepared queries retain validated dimensions, bit width, metric and kernel selection;
conversion checks both layouts and each logical code before writing output.

**FastScan LUT preparation**

`Lut` owns prepared bytes; constructor/reset check shape once, then check borrowed scratch
and resize owned storage.

Private `build_lut` performs preparation with the established shape and scratch; reset
reuses capacity.

**Query correction**

`BatchQuery` owns its LUT and scalar corrections; `SplitBatchQuery` additionally borrows the
rotated query for reranking.

Complete LUT reset before updating the query's metric and correction metadata.

Keep the v1 `compute` checks for each code view, finite factors, unpacked code values,
and finite output. Keep scratch APIs allocation-bounded as documented; pointer reuse
alone is not permission to skip validation. The FastScan scratch pointers are borrowed
only during preparation and must never become retained query storage. Test rejected
resets, scratch reuse, and changed records alongside normal numerical parity.

### Exception-safe state updates

Keep owned storage and its dimensions, masks, pointers and correction metadata
consistent when allocation or copying throws. For query/LUT, rotator and visited-set
assignment, perform potentially throwing storage work before publishing metadata.
When several owned containers must change together, prepare a complete replacement
and commit it with a non-throwing move or swap. Do not replace these assignments
with memberwise defaults without checking failure ordering and borrowed pointers.

The `load` of `ivf::IVF`, `hnsw::HierarchicalNSW` and `symqg::QuantizedGraph` reads the
file into a new object (`read_format2` or `read_legacy`) and commits it with the class's
defaulted move assignment, so a failed load leaves the index unchanged and a new member
cannot be left out. Every member must be nothrow move-assignable: IVF and HNSW declare the
operator `noexcept` and default it in their `.cpp` files (`hnsw.hpp` is included by
ISA-flagged sources, where an inline definition could be compiled with their flags), so a
member whose move can throw still compiles but terminates the load. HNSW holds its entry-point mutex through a pointer for
this.

The supported index classes (`IvfIndex`, `HnswIndex`, `SymqgIndex`, `IvfSsdIndex`) document a failure
contract per operation in their headers. For example, a failed IVF `add` leaves the index
unchanged, while a failed HNSW `add` may leave part of the batch in the index, which stays
safe to search, save and destroy. The Python classes are bindings over the first three classes and
keep no index data of their own, only a copy of the training parameters and an access lock. Inside, the unsupported `construct` of
`hnsw::HierarchicalNSW` can fail early, keeping the old index, or later, invalidating it.
IVF checks IDs against the stored count, not the live count, because all points may have
been removed. Do not promise rollback for every index mutation. When changing these paths,
keep the header comments true and test the documented post-failure state and subsequent
reuse (`tests/failures/` covers allocation failures, and IVF-SSD write failures).

Exceptions from parallel loops are captured inside each iteration and rethrown after all
workers join. `rabitqlib.quant` (`FirstFailure` in `python_bindings/quant_bindings.cpp`)
rethrows the exception of the lowest failing row, so the error a Python call raises does
not depend on the thread schedule. Elsewhere the rethrown exception can differ between
runs when several rows fail: `index_detail::ParallelException` (OpenMP loops in indexes
and clustering) and the parallel core encoders (`one_bit_compact_codes`, through an
`omp critical` section) keep the first exception captured, while the native-thread path
of `index_detail::parallel_for`, which HNSW insertion and IVF `add` use by
default, keeps the last. Keep each behaviour where it is; use the lowest-row rule for new
code whose error message users compare across runs.

### Reuse numerical helpers without changing contracts

Share an existing calculation in its owning module rather than copying it into
each caller or ISA backend. QG batch correction lives in the private
`src/fastscan/qg_estimator.hpp`; callers explicitly select the accumulator
compatible with the prepared LUT. Scalar word-interleaved binary query scoring
(`detail::ip_x0_q_impl`, used only by deprecated helpers) is compiled once in
`src/utils/warmup_space.cpp`; its layout is distinct from the 512-coordinate warmup
layout. Retain translation-unit-local linkage for shared implementation bodies
compiled under different ISA flags.

Prefer standard value copying and existing size/layout helpers over new wrappers
or cached values derivable from authoritative state. Preserve arithmetic order,
precision and ownership while consolidating code. In templated numerical paths,
retain the computation type (`T`) for norms and correction intermediates; do not
narrow a supported double path to float. Verify supported non-float paths as well
as dispatched float kernels when changing shared formulas.

### Add or change a SIMD kernel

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

### Stable core API changes

`core/api.hpp` is the source-stable float32 v1 boundary; the implementation is
`src/core/api.cpp`. See [its contract](docs/rabitq/core_api.md). Keep the frozen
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

### Change quantization or packing

Preserve the [rotation/padding](#rotation-and-padded-dimensions) and
[distance conventions](#distance-conventions). For shared layout, packing, factor or
distance-semantic changes, audit every producer, backend and consumer sharing the
contract. For a local implementation fix, identify its affected paths from the map
below and check those paths; broaden the audit if the shared contract changes.

- `core/encoder.hpp` and `core/detail/rabitq_impl.hpp`, with their compiled parts in
  `src/core/encoder.cpp`, `src/core/rabitq_impl.cpp` and `src/core/rabitq_impl_codes.cpp`;
- the frozen `faster_config` scales in `src/core/fast_scale_table.{hpp,cpp}`; never regenerate
  them or change their values;
- `core/data_layout.hpp` and `core/pack_excode.hpp` (`src/core/pack_excode.cpp`);
- SIMD pack, inner-product, and FastScan kernels;
- query-side factors in `core/query.hpp` (`src/core/query.cpp`) and `fastscan/query.hpp`;
- estimators in `core/estimator.hpp` and `fastscan/estimator.hpp`;
- IVF-RaBitQ, HNSW-RaBitQ, SymphonyQG, and IVF-SSD consumers;
- C++ tests for factor finiteness, reconstruction, sign convention, pack/unpack, and estimates.

Estimator and scan changes must also preserve [removal semantics](#removal-markers-and-search),
even when no file format changes.

#### Layout invariants

- `BatchDataMap`, `ExDataMap`, `BinDataMap`, and their const variants define raw-buffer sizes and
  offsets. Do not duplicate those calculations. Audit all producers and consumers when changing
  offsets, alignment, factor order, or code packing.
- Index format 2 writes these in-memory record layouts to the file as they are
  ([record layouts](formats.md#record-layouts)), so a change to a stored layout, offset, factor
  order or code packing is also a file-format change: follow [Change persistence](#change-persistence),
  and keep the frozen fixtures in `tests/fixtures/persistence/` loading.
- Downstream engines store these records and read the packed codes and the standard lookup table
  with their own kernels. Describe a change to anything listed under
  [data layouts and numerical semantics](docs/rabitq/advanced_api.md#data-layouts-and-numerical-semantics)
  in the release notes even when no signature changes, with migration steps where stored data
  or a caller's own kernels are affected.
- FastScan batches contain 32 vectors, including physical storage for tail batches. Distinguish
  logical point count from batch capacity.
- Retain explicit zero-residual sign-convention tests and factor-finiteness, reconstruction,
  pack/unpack, and estimation coverage. Test both `METRIC_L2` and `METRIC_IP` where supported.

#### IVF and HNSW bit widths

IVF/HNSW quantized total bits are one sign bit plus `ex_bits`, with totals 1 through 9.
IVF also accepts `nbits == 32`: one-bit filtering plus owned original float32 vectors
in place of extra-bit codes.

#### IVF formats and initialization

New IVF files use index format 2 (`docs/formats.md`): the resolved initializer type
is in `ivf_params`, and the routing data, including the HNSW graph, is a section of
the one file. Earlier `RABQIDX1` v2 files store the initializer type; files without it
(`RABQIDX1` v1, `RBFQRAW1` and unversioned files) infer the historical Flat/HNSW choice at
20,000 clusters, independently of current auto selection. Those layouts keep HNSW routing in the `<file>.hnsw` sidecar. New IVF auto
routing uses Flat below 5,000 clusters, Flat RaBitQ below 60,000, and HNSW otherwise.
These thresholds are kept together in `src/index/ivf/ivf_initializer.hpp`.
Legacy quantized files and raw v1 files infer 64-dimension padding.

#### Search defaults

IVF search defaults to HACC for 4–9 bits and standard FastScan for 1–3 bits or raw storage.

#### SymphonyQG storage

SymphonyQG supports raw storage (`quantization_bits == 0` in `QuantizedGraph`, `nbits == 32` in
`SymqgIndex` and Python) and quantized storage at 4 or 8 bits.

### Change an index API

The supported C++ index API is `IvfIndex`, `HnswIndex` and `SymqgIndex` in
`include/rabitqlib/index/*_index.hpp`, with the names, defaults and behaviour of the Python
classes, and their messages where those do not name Python values; the bindings wrap them.
The `ivf_ssd` component adds `IvfSsdIndex`, which has no Python binding; its engine is
private to `src/index/ivf_ssd/` and is not installed.
The classes the others wrap, `ivf::IVF`, `hnsw::HierarchicalNSW`, `symqg::QuantizedGraph` and
`QGBuilder`, are private since 0.10 (`src/index/{ivf/ivf,hnsw/hnsw,symqg/symqg,symqg/symqg_builder}.hpp`), without
documentation or a compatibility promise; the clustering sources use the graph classes, and
tests and the IVF search hot-path benchmark include them through `src/index`. They are also
the only writers of matrix-rotator files, which the supported classes do not offer but
readers must keep loading (`tests/fixtures/persistence/v0.9.0/`; see the
[fixture README](../tests/fixtures/persistence/README.md) for writing them from a later
release). Samples and docs use the supported classes.

Update the C++ declaration/implementation, the corresponding file in `python_bindings/`, Python
type stubs, tests, samples, and the relevant page under `docs/docs/index/`. Preserve public signatures where
possible; add a forwarding overload when evolving an API compatibly. Index construction
and buffer changes must also preserve the [ID marker](#search-buffer-id-marker) and
[borrowed-input lifetimes](#ownership-during-construction).

The four classes share the [index class contract](docs/index/usage.md#shared-index-class-contract):
thread counts, seed types, errors and null pointers. `tests/consumer/index_api_contract.cpp`
checks its C++ types at compile time against the installed headers, and the
`rabitqlib.VectorIndex` protocol (`python_bindings/__init__.py` and `__init__.pyi`, with
conformance checks in `tests/python/typing/public_api.py`) types the shared Python
members; change a shared member in all four classes and in both checks. A building
operation takes `std::optional<size_t> num_threads` and resolves no value in the class, to
0 or, for training, to `cp().num_threads`, never to the internal classes' default, which
ignores `OMP_NUM_THREADS`. The constructor
and the staged first `add` of `IvfIndex` and `HnswIndex` create the internal index from one
`IvfConfig` or `HnswConfig` (in their `src/index/*/*_index.cpp`); add a new creation setting
there, not as another getter read.

### Filesystem paths

Filesystem path strings are UTF-8 on Windows and native path bytes on POSIX. Use
`io_impl::filesystem_path` from `utils/path.hpp` before opening files or querying
filesystem metadata, including the HNSW sidecar of earlier IVF files. It converts UTF-8 to native Unicode
on Windows and preserves existing path bytes on Linux/macOS.

For path-only changes, check path conversion and the affected I/O operations; the
format audit below applies when serialized data or its interpretation changes.
Python path callbacks also follow the [binding rules](#change-python-bindings).

### Change persistence

Use the [path conversion helper](#filesystem-paths) for file access. Preserve
[removal markers](#removal-markers-and-search) and [stored rotation/dimensions](#rotation-and-padded-dimensions).

Frozen release-produced indexes and reference searches live in `tests/fixtures/persistence/`;
keep their provenance and hashes, and do not regenerate them with the current writer.
`tests/python/fixtures/` holds further frozen legacy index files and, under `quant/`, the
`rabitqlib.quant` byte formats; the same rule applies.

Index files are trusted input (see the [usage guide](docs/index/usage.md)): validate structure and sizes so
that corrupt or mismatched files are reported before allocation, without treating a
crafted file as a supported input.
Readers throw `rabitqlib::FormatError` (`include/rabitqlib/index/format_error.hpp`) for
any truncated, corrupt, mismatched or unsupported content, including errors raised by
shared validators while loading; only a file that cannot be opened throws a plain
`std::runtime_error`. Python maps it to `rabitqlib.FormatError`; rejection tests assert it.

A change to stored records or rotator bytes also belongs in the release notes for downstream
engines ([layout invariants](#layout-invariants)). Do not silently reinterpret an old file. Every index writes index format 2
([`docs/formats.md`](formats.md#index-format-2), container in `src/index/format/format2.*`); each
index's format 2 reader and writer are in `src/index/{ivf/ivf,hnsw/hnsw,symqg/symqg}_format.cpp` or
`src/index/ivf_ssd/persistence.cpp`, and its readers of earlier layouts in
`src/index/{ivf/ivf,hnsw/hnsw,symqg/symqg}_legacy.cpp`. Change the format
only by its [compatibility rules](formats.md#compatibility-rules): an additive change appends
header fields, adds sections, adds feature bits, or gives a nested blob's field a value that
its readers reject when unknown (such as a new rotator `method`), and keeps `version = 2`, because every 0.9
reader rejects any other `version`; a change an older reader cannot detect needs
`version = 3`. Each released format change adds a frozen fixture, plus synthetic "future"
fixtures for the rules (`tests/unit/rabitqlib/index/format2_test.cpp`). Use fixed-width fields
(earlier layouts store several `size_t` fields; keep their readers unchanged), validate sizes
before allocation, check every read, and keep a compatibility fixture or an explicit rejection
path. Changes to shared serialization helpers require auditing every format using them.
Every `save` writes through `index_detail::save_replacing` (`src/index/format/file_replacement.hpp`),
which writes a temporary sibling and renames it into place, so a failed save leaves an existing
regular file unchanged (a symlink or other non-regular destination is written in place); a new
writer must use it too. The sibling's name has a fixed length (`rabitqlib-<16 hex digits>.tmp`),
because a name that appends to the destination's can exceed the file system's limit. The
digits mix a random number with a hash of the destination, and the writer's own open creates
the file: creating it first and opening it again fails under a umask without owner write.
Every index still reads its earlier layouts: IVF-RaBitQ's `RABQIDX1` versions, its raw-vector
layout `RBFQRAW1` and unversioned files, HNSW-RaBitQ's unversioned layout, and SymphonyQG's
versioned quantized layout and raw fallback. Preserve those readers unless a breaking change is explicitly requested. When a writer moves to
a new format, freeze the last files of the old writer as release-produced fixtures first.

### Change Python bindings

Shared NumPy and string conversion helpers live in `python_bindings/bindings_common.hpp`. Register
index-specific APIs in their own binding file and export public classes from
`python_bindings/__init__.py`. Validate rank, dimensionality, state, and parameter ranges before
entering the core. A binding over a class that implements the Python workflow in C++, such as
`IvfIndex`, `HnswIndex` or `SymqgIndex`, leaves the state checks and the removal-ID range to
that class, and for IVF the `reserve_cluster` cluster-ID range. It keeps the conversions and
shape checks, the `add` cluster-ID range and the `num_points` sign checked before narrowing, the
`k` range checked before allocating outputs, and checks whose messages name Python values such as
`None`.
Be deliberate about `py::array::forcecast`: it permits dtype/layout copies and
must not be used where callers expect in-place mutation or pointer identity.

C-contiguous NumPy storage is not necessarily aligned even to `alignof(T)`.
`ensure_2d_array` copies misaligned inputs into an aligned owner; one-dimensional
ID conversion uses packed reads in `checked_cluster_ids`, which validates cluster IDs
before narrowing them to owned PID storage, and in `copied_ids`, which makes an aligned
`Id` copy whose range the index checks. Reuse these helpers rather than directly
dereferencing a possibly misaligned typed pointer. Removal IDs are checked against
stored count, including removed records, rather than live count.

Resolve filesystem-path conversion callbacks (`__fspath__`) before acquiring
`IndexAccess` guards. Keep NumPy array conversion, including `__array__` callbacks,
inside the guard's lifetime so concurrent conflicting operations are rejected during
conversion. Acquire and destroy guards with the GIL held, release the GIL only inside
their lifetime, and keep converted owners alive until reacquisition.

Python wrappers use `IndexAccess` for concurrent reads and fail-fast exclusive updates.
Settings that Python changes through a returned reference, such as `cp`, take no guard: keep
them in the wrapper and copy them into the native index or the call's parameters with the GIL
and the write guard held before releasing the GIL.
Extract native pointers before releasing the GIL and keep search parameters local to
each call. C++ callers synchronize index mutations themselves.

Keep `python_bindings/__init__.pyi` (and `python_bindings/quant.pyi` for `rabitqlib.quant`)
and runtime docstrings synchronized with public
signatures, defaults and accepted inputs. For changes to Python API signatures,
type declarations or accepted-input contracts,
rebuild/install in the existing environment and run the
[editor and type checks](../tests/README.md#python-editor-support):

```bash
python -m pytest tests/python/test_editor_support.py tests/python/test_quant_editor_support.py tests/test_mypy.py tests/test_pyright.py -q
```

These checks require the `test,typing` extras and Node 24 as described there.
The mypy and Pyright tests live outside `tests/python` and are not selected by a
plain `python -m pytest` run with the repository's default `testpaths`.

The stubs also generate the Python API reference: add new public `rabitqlib` names to a
page in `docs/docs/api/` and run
`python -m mkdocs build --strict --config-file docs/mkdocs.yml`.

## Naming conventions

### Index variable names

Use the same name for the same role across IVF, HNSW and SymphonyQG. Choose the
role and unit first; similar-looking parameters can have different contracts.
These conventions apply to new internal variables and compatible renaming work.

| Concept | Preferred names |
| --- | --- |
| Dimensions and counts | `dim`, `padded_dim`, `num_points`, `num_queries`, `num_clusters` |
| Index state | `max_elements_`, `num_stored_points_`, `num_points()` |
| Identity and outputs | `internal_id`, `label`, `cluster_id`, `result_ids`, `distances` |
| Search | `candidate_set`, `search_pool`, `result_pool`, `ef_search`, `ef_construction`, `nprobe` |
| Storage | `*_offset_`; record/link byte sizes named after the stored object |
| Parallelism and encoding | `num_threads`, `num_workers`, `fast_quantization` |

#### Names and units

**Dimensions**

`dim` is the original dimension at an index boundary; `padded_dim` is the rotated, padded
dimension. A lower-level helper's `dim` describes its own input shape.

**Counts**

`num_points` for an input batch or a builder's point set; `num_queries` and `num_clusters`
for those input counts. A partial encoding batch uses `batch_size`.

**Index state**

`max_elements_` for configured logical capacity; HNSW uses `num_stored_points_` for stored
records, including removals. IVF derives stored count from capacity once it is trained or
loaded. The public `num_points()` counts live records. QG has no removal and derives both
counts from capacity only after construction completes.

**Point identity**

`internal_id` for graph slots; `label` for a caller-visible HNSW label;
`cluster_id` for centroid routing. A point's HNSW label is its slot. Files from releases
up to 0.9 can store points in other slots, so `load` moves each point to the slot of its
label (`move_points_to_labels`) and rejects labels that are not a permutation of the slots.

**Search outputs**

`k` for requested result count, `result_ids` for ID-only output arrays, `distances` for
their scores. `results` may hold complete distance/ID records. The supported `*Index`
classes keep the Python name `ids` for search output and `remove` input.

**Search state**

`candidate_set` for indexing traversal candidates and `search_pool` for querying traversal
candidates, `result_pool` for retained results (HNSW retains `nearest_candidates` for query
results and `top_candidates` for construction/pruning candidates), `query_wrapper` for query
preprocessing objects, `visited` for visited state.

**Search windows**

`ef_search` for a per-call graph window, `kDefaultEfSearch` for HNSW's fixed fallback, and
`ef_construction` for graph-building search breadth. IVF's `nprobe` counts clusters and
remains distinct.

**Distances**

`query_centroid_ip` for a dot product, `residual_norm` for a residual norm,
`estimated_distances` for estimated score arrays, `lower_bounds` for pruning bounds, and
`dist_k` for the current result cutoff. Do not conflate squared L2 with L2 or an IP distance
with a dot product.

**Storage**

Name byte sizes after the stored object: HNSW's `level0_record_bytes_` is one complete
level-0 record; `upper_layer_links_bytes_` and `level0_links_bytes_` are one node's
adjacency-list sizes at the respective levels, including their headers. QG uses
`record_bytes_` for one complete record. Storage offsets use `*_offset_`: bytes are
implicit, so do not add a `_bytes` suffix. PiPNN scratch uses `points_buffer_size`,
`distances_buffer_size` and `worker_buffer_size`, with a declaration comment specifying
float-element counts.

**Threads and encoding**

`num_threads` for a requested limit, `num_workers` for the resolved worker count requested
from the runtime (OpenMP may use fewer threads), and `fast_quantization` for the fixed-scale
encoding option.

#### Compatibility and algorithm-specific names

Keep short loop indices and conventional mathematical symbols where their role
is local and unambiguous. HNSW's `M` remains its algorithm-specific configuration;
its upper and base layers use `upper_layer_max_degree_` and
`base_layer_max_degree_`. QG's `max_degree_` is its fixed row degree, a multiple
of 32. These settings are not interchangeable.

Public names and Python keywords are compatibility contracts. For example, the Python
vocabulary `seed`, `train`, `obj`, `nsplit`, `final_obj` and `niter` retains its spelling. Since 0.9, Python
spells each concept one way on the index and k-means classes: `ef_search`,
`ef_construction`, `max_degree`, `nbits` (32 for raw storage), `routing` and `capacity`
(#232, #233). The C++ index classes and `QGKMeansParameters` use the same names; the index
classes also take `Id` (`int64_t`) IDs with `kNoId` for an empty result slot, and
`num_threads == 0` for every available CPU, capped by `OMP_NUM_THREADS`.
`QGKMeansParameters` and `SymqgIndex` convert `nbits == 32` to the 0 that `QGAssigner` and
QG take as `quantization_bits`. C++ parameter names may be clarified without changing types,
order or defaults. Keep declarations, definitions and comments in agreement; do not rename
methods or literals by textual substitution.

Storage-mode parameters also retain their contracts: IVF/HNSW use `nbits()`
with separate internal `ex_bits_`; IVF additionally accepts 32 for raw-vector
reranking. QG uses `quantization_bits()` with 0 for raw storage and 4/8 for packed
vectors; `SymqgIndex::nbits()` reports 32 for raw storage. Naming work does not change
these values, allocation sizes, numeric operations, serialized field order, or ownership.

### Numerical module variable names

Apply the same role-based naming to Core, FastScan, clustering and SIMD. Preserve
public and protected names, Python keywords, field order and numerical operations.

- Use `query_wrapper` for prepared query objects. Retain the existing `G_*`
  private correction-field names where they identify mathematical coefficients.
- Distinguish a scalar `estimated_distance` or `lower_bound` from batch outputs
  `estimated_distances` and `lower_bounds`. Keep `ip_x0_qr` where it identifies the
  mathematical intermediate used by refinement.
- Use `lookup_table` for FastScan table pointers and `accumulated_values` for
  integer accumulation outputs. Retain `lut` in compact local kernels where its
  role is clear.
- Clustering's private state uses `dim_`, `num_points_`, `num_clusters_`,
  `num_workers_` and `data_`. Keep public `d`, `k`, `num_threads` and the graph parameter
  names (`ef_search`, `graph_build_iterations` and, since 0.9, `max_degree`,
  `ef_construction` and `nbits`) compatible.
  Per-point centroid IDs are `assignments` (arrays) and `cluster_id` (scalars);
  `label` stays reserved for HNSW's caller-visible labels.
- FHT backend arguments use `rotated_data`, `padded_dim`, `trunc_dim` and
  `scale_factor` consistently across declarations, dispatch and implementations.
  A lower-level kernel's `dim` still denotes that kernel's own input shape.

Keep short mathematical symbols, loop indices and SIMD register names when their
meaning is local and clear. Naming cleanup must not alter formulas, arithmetic
order, packed layouts, ISA selection or runtime behavior.

### Library-wide code conventions

These rules apply to new and changed code; the listed exceptions predate them.

- **Identifiers.** `.clang-tidy` checks the case of every identifier kind and lists
  the public spellings kept for compatibility; extend those lists only for retained
  public API. Naming findings fail the clang-tidy check like any other. Template
  parameters are PascalCase; `T` is the floating-point element type and `TP` the
  code or ID element type.
- **Linkage.** Follow [Implementation linkage](#implementation-linkage) for code
  compiled under several ISA flags, including public headers that ISA-flagged sources
  include. Other header functions are plain `inline`, and helpers used by one `.cpp`
  file go in an anonymous namespace.
- **Namespaces.** Internal code uses `<module>::detail` or an anonymous namespace.
  Existing public `*_impl` namespaces are compatibility names, not a pattern.
- **Errors.** New messages read `"<Component> <text>"` with the component `HNSW`,
  `IVF`, `IVF-SSD`, `QuantizedGraph`, `PiPNN`, `FastScan` or `FastScan high-accuracy`,
  no colon after it and no trailing period. Core keeps identifier-first messages. The
  supported `IvfIndex`, `HnswIndex` and `SymqgIndex` classes raise the messages Python
  shows, and `IvfSsdIndex` words its own the same way:
  most argument errors start with the lowercase parameter name and state errors with
  the class name. Some older index-file messages (for example `Invalid padded
  dimension in IVF index file`) are asserted by tests and keep their wording; changing
  a Python-visible message is a behavior change. Allocation failure throws
  `std::bad_alloc`.
- **Comments.** Use `//`; keep `/** */` for public API documentation blocks and state
  preconditions as sentences (`// Requires ...`).
- **Tests.** Name new suites `<Module><Area>Test` (`Hnsw`, `Ivf`, `Qg`, `FastScan`, ...)
  with PascalCase test names and no underscores. Older suites such as `ThreadCount`
  keep their names because CI filters select them. Test constants use `kDim`, `kCount`,
  `kNumQueries` and `kTopK`. Renaming a suite requires updating the GoogleTest filters
  in `.github/workflows/test.yaml` and `tests/CMakeLists.txt`.

## Technical contracts

### Module build boundaries

CMake exposes `rabitqlib::core`, `rabitqlib::fastscan` (depending on core) and
`rabitqlib::index` (depending on FastScan). No upward header, object or symbol dependencies
are allowed. For core alone disable `RABITQ_BUILD_INDEX` and `RABITQ_BUILD_FASTSCAN`.
`rabitqlib::ivf_ssd` depends on index and links libaio privately. The default,
`RABITQ_BUILD_IVF_SSD=AUTO`, enables it on Linux when index is enabled and CMake
finds libaio. Use `ON` to require it or `OFF` to omit it. Only this component installs
its headers and `cmake/rabitqLibaio.cmake`. The installed package looks up libaio on
the consumer's system because static linking requires it there too.
Install only enabled components and their dependencies; core-only installs exclude
FastScan/index/clustering. No install contains the vendored hnswlib. Library sources and
their tests include it only through `src/index/ivf/hnswlib.hpp`, which compiles it under the
private namespace `rabitqlib_hnswlib` so that a program using upstream hnswlib cannot
replace the library's copies at link time. Index installs carry its license as
`share/doc/rabitqlib/hnswlib-LICENSE`, and wheels as `rabitqlib/licenses/hnswlib.txt`.
`benchmarks/core/` links only core.
Python is a MODULE extension with build-tree alias `rabitqlib::python` and import name
`rabitqlib`, not a C++ link library or installed C++ component.

The 0.7.0 refactor removed `rabitqlib::rabitqlib`, `defines.hpp`, `quantization/`,
`utils/rotator.hpp` and generic `index/{query,lut,estimator}.hpp` forwarders. Migrate
consumers to canonical `core/` and `fastscan/` headers and, for indexes, to the supported
`index/{ivf,hnsw,symqg}_index.hpp` classes ([Change an index API](#change-an-index-api));
do not restore umbrellas/forwarders to bypass migration failures. See the
[migration guide](docs/modular_migration.md).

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
[installed consumers](../tests/README.md#core-only-cmake-package-tests).

### Rotation and padded dimensions

Indexes quantize and search in the rotated, padded domain. FHT rotation, RaBitQKMeans, QGKMeans,
SymphonyQG, IVF (all bit widths), and HNSW pad to multiples of 32; IVF-SSD pads to multiples
of 64, which its in-memory dimensions (`mem_dim`) also are. Packed extra-bit
and sign codes retain the historical full 64-coordinate blocks and compact final
32-coordinate tails. Binary query planes round their scratch storage up to
whole uint64_t words; 32-coordinate padding keeps HNSW record strides PID-aligned. Callers
provide vectors in the original `dim`, while internal code and quantization buffers
generally use `padded_dim`. A buffer allocated for `dim` must never receive `padded_dim` values.
Centroids, data, and queries compared by the same estimator must be in the same domain.

What the library knows about each `RotatorType` (its blob method ID and name, the
dimensions it accepts, its padding, the size of its saved state and how to create it)
lives in one table, `kRotatorTraits` in the private `src/core/rotator_traits.hpp`, with
the rotator blob layout. The rotators, `choose_rotator`, `make_rotator_for_loading`,
`supported_dim`, both blob codecs (`src/core/blob.cpp` and, through a relative include,
`python_bindings/quant_bindings.cpp`) and the index readers look types up there. Which
types a format or index accepts (FHT only in HNSW; no FHT/block in the layouts before index
format 2) stays with that format. A new type gets a row and an ordinal at the end of
`RotatorType`, whose values are frozen. `Rotator` cannot be implemented outside the library:
its constructors are private, so a derived class cannot be constructed, and the rotators
are `final`. `RotatorTestAccess`, a friend of `Rotator`, is reserved for the tests.

Rotator state is part of persisted index state. Loading an index must restore the exact rotation
used at construction; generating a new random rotator produces silently incorrect distances.
Honor stored padded dimensions instead of recomputing them from current defaults. Index format 2
and IVF `RABQIDX1` v1 and v2 files explicitly store this field; preserve it. Only legacy unversioned
quantized IVF files and old raw v1 files omit it and infer historical 64-dimension padding.
Unreleased pad16 files whose stored dimension is not divisible by 32 are rejected.

### Distance conventions

The library supports `METRIC_L2` and `METRIC_IP`. Some internal helpers represent inner-product
distance as `1 - dot_product`, and estimator correction terms differ between metrics.
`METRIC_COSINE` exists only at the ANN index boundary: an index holds its metric as an
`index_detail::StoredMetric` (`src/index/common/stored_metric.hpp`), whose
`kernel()` is `METRIC_IP` for cosine and whose `metric()` is what callers see. It converts to
neither implicitly, so every use names `kernel()` or `metric()` where it picks one. The index normalizes
inputs where they enter (`src/index/common/cosine.hpp`) and records the metric in its file. Files before
format 2 store the kernel metric only; readers keep it with `StoredMetric::from_kernel`, which
leaves an invalid value for the existing checks to reject.
The normalization arithmetic and which centroids are normalized are part of the file format
([Metrics](formats.md#metrics)); keep `cosine.hpp` and the `given` path of `set_centroids`
consistent with it.
Quantizers, FastScan, clustering, the IVF initializers and IVF-SSD reject it. Do not reuse
an L2 norm/correction formula for IP merely because both paths compile. Test ordering and returned
distance semantics separately.

### Search-buffer ID marker

`SearchBuffer` uses the top bit of `PID` as an internal checked marker. Real point IDs therefore
must remain below `buffer::kSearchBufferMaxPointCount`. An empty result slot holds `kPidMax`
inside; the supported index classes return it as `kNoId` (-1). Do not change `PID`, sentinel values, or
checked-bit manipulation independently. IVF-SSD uses no marker in its result buffer.
It uses 32-bit IDs up to 2^32 points and 64-bit IDs above that, and returns `kNoId`
for empty slots.

### Ownership during construction

Some index builders retain non-owning access to input vectors only during synchronous construction.
Do not extend such a pointer's lifetime without introducing explicit ownership. The Python
wrappers pass `add` an owned, validated copy of the cluster IDs.

### Removal markers and search

Apply the relevant index's rules when changing estimators, scans, graph traversal,
updates or persistence. These markers affect live search as well as saved files.

#### IVF removal

IVF-RaBitQ `remove` stores a removed point as `f_add = +inf` inside the existing batch data, so it needs no
discriminator. No index written before `remove` existed has an infinite `f_add`, so nothing in an old
file is reinterpreted. In the legacy file formats readable by release 0.5.0, that reader also
excludes removed points. This compatibility of the removal marker does not extend to index
format 2, which the current writer uses: releases up to 0.8 cannot read current saves, even when
resaving a loaded legacy index. Keep this convention when touching IVF-RaBitQ code:

- Every estimator and scan path must turn `f_add = +inf` into an infinite estimated distance and an
  infinite lower bound, and never into NaN. A NaN distance would enter the result buffer.
- `fastscan::unpack_codes` must stay the exact inverse of `pack_codes`; `IVF::add` uses it to refill
  the partial last batch of a cluster.
- `IvfRemoveTest.ExcludesRemovedPointsOnEveryScanPath`, `IvfRemoveTest.SurvivesSaveLoadAndLaterAdds`,
  and `FastScanPackingTest.UnpackInvertsPackIncludingTailsAndDoesNotOverrun` guard these rules.

#### HNSW removal

HNSW-RaBitQ `remove` sets the high bit (`kRemovedMask`) of the stored cluster ID. `construct` and `load`
cap the number of clusters at 2^31, so no index written before `remove` existed has that bit set and
nothing in an old file is reinterpreted. A file that has removals is rejected by releases 0.3.7
through 0.5.1, whose `load` range-checks every cluster ID; that rejection is the compatibility path.
It does not extend to index format 2, which the current writer uses: releases up to 0.8 cannot read
current saves. This mark is unrelated to the `SearchBuffer` ID marker. Keep these rules when touching HNSW-RaBitQ code:

- Read cluster IDs only through the masking accessors. Internal code (estimators,
  routing, and the `add` reconstruction) uses the unchecked private `stored_cluster_id`;
  the public `cluster_id_of` adds storage and label checks, so it must stay out of the
  per-candidate search kernels.
- A removed point stays in the graph: base-layer search still inserts it into `search_pool`, and
  `add` may link to it. Only the result buffer skips it, including when it is the entry point.
- `load` masks the bit before range-checking the cluster ID.
- `HnswRemoveTest.SearchReachesLivePointsThroughRemovedOnes`,
  `HnswRemoveTest.SurvivesSaveLoadResizeAndLaterAdds`, and
  `HnswRemoveTest.LoadRejectsAnOutOfRangeClusterEvenWithTheMark` guard these rules.

#### HNSW insertion locks

Concurrent HNSW-RaBitQ insertion (`add_point` and `add_point_quant` in `src/index/hnsw/hnsw.cpp`)
is deadlock-free only because of the following protocol; keep it when changing insertion:

- Each insertion holds its own node's mutex (`link_list_locks_[new_node_id]`) for the
  whole insertion.
- While holding it, the insertion takes at most one other node mutex at a time: one per
  visited node while searching a layer, one per selected neighbour while linking.
- Layers are processed from the top down, and a new node becomes reachable on layer L only
  after its own insertion has finished searching layer L. An insertion on layer L therefore
  waits only for insertions that finished searching layer L before it did; they may still
  be linking on L. Those never wait for it: they chose their layer-L neighbours before it
  became reachable on L, and it is not yet reachable on any lower layer.
- `entry_point_mutex_` is taken right after the node mutex, before the new node is
  reachable, and is held for the whole insertion when the node raises the top layer. An
  insertion waiting for it holds only its own unreachable node, so no cycle can form.

Do not replace the per-node mutexes with striped locks: two nodes sharing a mutex would let
an insertion block on the mutex it already holds. Keep one mutex per capacity slot for the
life of the index; creating them for each `add` call instead would cost O(capacity) per call.

Insertion must not introduce shared random state. A point's level stays a pure function of
the seed and its label (`point_level` in `src/index/hnsw/hnsw.cpp`; 100 for a file without a
seed), so levels do not depend on thread scheduling, on save and load, or on an earlier
failed attempt, and a single-threaded build stays deterministic.

### Dispatch conventions and coverage

#### Backend locations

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

#### Backend selection and startup

Select a cached function pointer through the private shared resolver in
`src/simd/dispatch_resolver.hpp`. Core, FastScan and HNSW-RaBitQ have separate dispatch translation units.
The x86 order is AVX-512, AVX2/FMA, then the portable generic implementation. ARM64
selects NEON for raw float and float-to-uint8 distances, FastScan, packed-code dot
products (1–8 extra bits), masked sums, binary warmup, HNSW-RaBitQ search, and FHT/block
and FHT/Kac rotation including sign flipping, query-bit transposition, uint8/uint16
scalar quantization, and FastScan LUT construction. Extra-code packing retains a
portable scalar implementation.
Cache selection in thread-safe function-local statics, including tables; public calls must
work before `main()` regardless of translation-unit initialization order. Public wrappers
do not repeat feature checks.
Standard FastScan accumulation requires AVX2/FMA, AVX-512, or NEON and throws
`std::runtime_error` when no supported SIMD backend is available. Its scalar kernel
is retained as a correctness reference only, never as a runtime fallback. Failing loudly
is deliberate: a silent fallback would run every FastScan scan on the scalar reference
kernel with no signal to the caller, and every platform in the supported CPU baselines
provides one of these backends.

#### CPU predicates and compiler flags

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

#### Paired LUT production and consumption

FastScan selects one immutable private `Backend` in `src/fastscan/fastscan_backend.hpp`
and `fastscan_dispatch.cpp`. LUT production, HACC conversion, accumulation and batch
correction must be chosen as a compatible group. Standard LUTs share consecutive
16-entry tables; HACC has paired 32-byte planes (AVX2/generic/NEON) or grouped 64-byte
planes (AVX-512). These are transient query layouts, not persisted-code formats.
Do not select producer and consumer independently when adding a backend.

#### Dispatch boundaries

Dispatch once at a generic operation boundary. Warm wrappers cache their selected
function pointer; keep feature selection and backend-table access in cold initialization.
A backend may directly compose an accumulator only when its LUT layout is established.
AVX-512 batch correction does so. Explicit AVX2/generic correction entry points also
accept host-prepared queries and intentionally retain host accumulation dispatch;
their function name alone does not specify the LUT format. Estimator templates require
explicit accumulator arguments so new call sites must make this choice deliberately.
Never bypass public dimension checks, unsupported-CPU errors or initialization safety.

#### Hot-path measurements

Keep performance regression workloads in [component hot-path benchmarks](../benchmarks/hotpaths/README.md).
Validate numerical results first, then inspect generated code and alternate comparable
baseline/candidate runs. Keep failed experiments and quality results. Fusion, inlining,
scratch reuse and dispatch changes need measurements across relevant vector sizes;
a short-vector improvement does not justify applying it to wider vectors.

#### Implementation linkage

Put calculations and scratch-storage helpers outside the dispatcher. Shared implementation
headers use internal linkage so independently compiled backends retain their own bodies.
This includes public headers reached from ISA-flagged sources: keep their non-template
helpers `static inline` rather than plain `inline`. Template code instantiated in an
ISA-flagged source must depend on a type local to that source, as the HNSW kernels do:
`src/index/hnsw/hnsw_search_*.cpp` keep their `Kernel` types in an anonymous namespace and
only traverse the graph. Query preparation, centroid distances, acquiring the visited set
and search buffer, and result formatting run in generic code
(`HierarchicalNSW::search_knn_sorted_with`). The visited set's hash-table spill path is
compiled once in `src/index/common/visited_set_hash.cpp`. Other calls inside a `Kernel` template
that do not depend on `Kernel`, such as search-buffer operations, stay safe only while
the compiler inlines them. `scripts/check-isa-symbols.sh` checks Release builds; see
[ISA symbol check](#isa-symbol-check).
Installed headers should not define code the compiler can vectorize, since each
consumer file compiled with other ISA flags emits its own weak copy
([Consumer ISA probe](#consumer-isa-probe)); compile it in the owning module's sources.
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
`CoreTemplateTypeSets.*` tests check both). FastScan follows the same rule:
`Lut<T>` and `BatchQuery<T>` (float and double) and `SplitBatchQuery<float>` are
explicitly instantiated in `src/fastscan/`, `fastscan::pack_lut`, `qg_batch_estdist`,
`quant::quantize_one_batch` and `quant::quantize_qg_batch` declare explicit specializations, and
`tests/core_consumer/fastscan_template_types.cpp` with the `FastScanTemplateTypeSets.*`
tests check them. The float-only FastScan entry points that only check and forward, the
five-argument `split_batch_estdist` and `qg_batch_estdist_mask`, are plain functions
compiled in `src/fastscan/estimator.cpp`, so they need no consumer ISA probe.
The internal class templates `clustering::detail::LloydKMeans` and `qgemeans::detail::EMeans`,
which serve closed sets of assignment policies, close those sets at link time instead: their
installed headers only declare the members, library sources define them (`LloydKMeans` in
the private `lloyd_kmeans_internal.hpp`, `EMeans` in `qgemeans.cpp`), the library explicitly
instantiates the supported specializations (`template class`), and the installed headers
declare those `extern template`. Another policy still compiles but
its members are undefined at link time; tests instantiate their own `LloydKMeans` policies
through the private header. Special members of such a template may be defined outside the class as
`= default` and emitted by the explicit instantiation: MSVC emits them there, but not an
explicitly specialized member defaulted outside the class
(`template <> X<float>::X(X&&) noexcept = default;`, see `src/fastscan/lut.cpp`), which needs
a written body. GCC and Clang accept a `noexcept` move defaulted outside the class even when
a member's move may throw, so pair it with a `static_assert` that the members move without
throwing, as `src/clustering/` does for each policy's `ModelState`.
The AVX FHT intrinsics in `src/simd/fht_kernels.hpp` use the private kernel namespace
for the same reason. Rotation uses this implementation on GCC, Clang, and MSVC;
no assembler is required. Keep the FFHT attribution comment in the intrinsics
header intact. The intrinsics reimplement the transform following FFHT's stage
schedule without copying its code, so the header does not carry FFHT's MIT notice;
code copied from FFHT must bring that notice with it.

#### Eigen isolation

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

#### Public entry points

Preserve existing public names and namespaces, including legacy functions with `_avx` in
their name that now dispatch at runtime. The explicit `_avx2` and `_avx512` entry points
are for selected kernels and capability-guarded backend tests; no installed header declares
them.

#### Kernel coverage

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

Complete estimator runs in the selected backend; non-float template paths remain generic.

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

#### Portable builds and test coverage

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

## Performance and release validation

### Performance and compatibility

- Use fixed-width integer types for new serialized values and persisted index data;
  existing `size_t` fields change only with a format version bump.
- Preserve existing public headers, aliases, and index formats unless a change
  is explicitly documented as breaking.
- Add backend-independent tests when introducing or changing SIMD kernels.
- Keep scalar, NEON, AVX2, and AVX-512 implementations behaviorally equivalent.
- Benchmark allocations or algorithm changes in search and quantization hot
  paths, and substantiate performance claims with benchmarks. Run correctness
  tests first and include commands, dataset, CPU, compiler, ISA, thread count,
  latency/throughput, and quality results in the pull request. Correctness fixes
  may omit benchmarks with a documented justification; do not make unmeasured
  performance claims.
- Preserve estimated-distance semantics. Before comparing recall, state the
  metric, workload, and acceptable recall tolerance, using repeated baseline
  measurements where relevant. Keep inputs, seeds, and search parameters fixed.
  Evaluate distance-estimate numerical error separately with justified numerical
  tolerances; deterministic SIMD backends need not produce bitwise-identical
  floating-point results. Report observed differences. Agree on intentional
  speed–quality tradeoffs before implementation; measurement tolerance does not
  authorize a quality reduction.
- Avoid unrelated refactoring or formatting in performance-sensitive changes.

### Downstream compatibility validation

Before a release, check the real downstream integrations on Linux x86-64.
Pin each downstream to a tag or commit and verify it uses the candidate library.
These checks are currently manual and are not enforced by release CI.

| Downstream | Minimum checks |
| --- | --- |
| [txtai](docs/integrations/txtai.md) | Through its `rabitq` adapter (0.9 needs txtai 9.15.0 or later): IVF/HNSW build, query and save/load; IVF append/delete. |
| [zvec](docs/integrations/zvec.md) | Build its RaBitQ components with candidate core/FastScan; exercise IVF/HNSW build, query and save/load. Recheck the interfaces it uses against the [provisional advanced API](docs/rabitq/advanced_api.md) and note changes in the release notes. |

Use small, fixed inputs to check IDs, score conventions, recall against exact
search, and save/load consistency. Set quality thresholds and numerical tolerances
before running, and compare with the previous supported library version.
For updates, check that added vectors are retrievable and deleted IDs stay absent
after save/load. Follow the operations supported by the pinned downstream adapter.

Record library/downstream revisions, platform, commands, results and untested scope
in the release PR or issue. Investigate failures and clearly identify skipped checks.
See [release preparation](maintaining.md#publishing-a-release).
