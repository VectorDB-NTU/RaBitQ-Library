# Development checks

Part of the [development reference](../development.md); the
[consumer ISA probe](consumer-isa.md) has its own page. Run commands from the repository root
in your activated [project environment](../../.github/CONTRIBUTING.md#python-environment),
after installing the
[source-build prerequisites](../../.github/CONTRIBUTING.md#setup-for-code-changes), and
refresh APT package lists with `sudo apt-get update` before installing tools.

## Compiler and tool versions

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
[setup-clang](../../.github/actions/setup-clang/action.yml).

## C++ formatting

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

## Python formatting and linting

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
[the maintainer reference](../maintaining.md#publishing-a-release).

## Shell scripts

Run ShellCheck after changing a contributor or automation script:

```bash
sudo apt-get install shellcheck
shellcheck scripts/*.sh sample/run_cpp.sh sample/run_python.sh
```

This matches CI's script set. Also pass any changed shell scripts outside
`scripts/` to `shellcheck` explicitly.

## ISA symbol check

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

## Static analysis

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

### Include dependency reports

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
[its README](../../tests/fixtures/persistence/README.md).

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

### Focused static analysis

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
