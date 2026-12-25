# Consumer ISA probe

Part of the [development reference](../development.md); run the commands from the
repository root. For how to write header code, see
[Implementation linkage](simd.md#implementation-linkage); the
[ISA symbol check](checks.md#isa-symbol-check) looks for weak functions that the library's
own sources emit with different code under different ISA flags.

The same weak-copy problem reaches consumers: a program that includes installed headers in
files compiled with different ISA flags gets one copy of each inline function per file, and
the linker keeps one of them for every caller, including calls from the static library
itself ([C++ integration](../docs/cpp_integration.md#choose-a-component)). This check covers
that side. Since 0.10 no function it covers diverges, and the allowlists below must stay
empty:

```bash
./scripts/check-consumer-isa.sh [WORK_DIR]           # compare with the allowlists
./scripts/check-consumer-isa.sh --update [WORK_DIR]  # rewrite them (toolchain changes)
./scripts/check-consumer-isa.sh --compiler gcc [WORK_DIR]  # one compiler's half
./scripts/check-consumer-isa.sh --update-from DIR    # rewrite them from a run's lists
```

## Requirements and compiled units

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

## What counts as a divergence

A copy of a weak function includes the local functions its code reaches (GCC clones and
`.cold` parts, OpenMP bodies, `static` helpers), since the linker keeps them with whichever
copy it picks, and copies from different units of one compiler are compared with each other.
A function fails when an AVX-512 copy contains zmm, an opmask register, any EVEX-encoded
instruction or a VEX-encoded ymm instruction and a baseline copy contains none. Copies that
differ only in VEX-encoded scalar or xmm instructions (including FMA and AVX2) are accepted,
which is why programs that mix ISA flags need a CPU with those extensions (see the C++
integration page).

At `-O0` compilers emit every inline function, and every special member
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

## Run one compiler's half

`--compiler gcc` or `--compiler clang` runs one compiler's half, as each CI job does. It
needs only that compiler besides the tools, builds and installs with it, compares only its
entries and checks only its version; with `--update` it rewrites only its entries and
version. Copies of different compilers are never compared with each other, so the two
halves together find what a full run finds. The Eigen include check below uses GCC's
preprocessor and belongs to GCC's half.

## Allowlists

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

## CI jobs and the reference toolchain

CI runs the check when `include/`, `src/`, the root `CMakeLists.txt`, `cmake/`,
`.github/workflows/test.yaml` or the checker change, as
one job per compiler, `Consumer ISA probe (gcc)` and `Consumer ISA probe (clang)`: compiling
takes most of the time on a four-core runner. `Consumer ISA probe`, a required check on
`main`, [summarizes them](../maintaining.md#matrix-summary-checks). Each job uploads its `WORK_DIR`'s
lists and report, as the artifact `consumer-isa-lists-gcc` or `consumer-isa-lists-clang`,
whether it passes or fails.

The CI toolchain is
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

## Update the allowlists from a CI run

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

## Move to new compiler releases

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

## Limits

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
