# Component hot-path benchmarks

These deterministic benchmarks retain the small workloads that exposed modularization
costs. They complement the [stable core benchmark](../core/README.md) and
[full ANN benchmarks](../README.md); their throughput is not end-to-end ANN QPS.

Enable `RABITQ_BUILD_BENCHMARKS=ON` in a Release build. Targets follow enabled components:

| Executable | Dependency | Measurement |
| --- | --- | --- |
| `rabitq_core_hotpaths` | core only | One-bit compact encoding or raw L2 calls |
| `rabitq_fastscan_hotpaths` | FastScan | Cached standard/HACC batch scoring |
| `rabitq_load_hotpaths` | index | HNSW centroid-sidecar load and validation |
| `rabitq_ivf_add_hotpaths` | index | One `IvfIndex::add` call on a freshly loaded index |
| `rabitq_ivf_search_hotpaths` | index | Batched IVF search and Recall@10 on a saved index; see [below](#timing-and-correctness-contract) |
| `rabitq_facade_benchmark` | index, public classes only | IVF, HNSW and SymphonyQG build, load and search; see [below](#public-class-driver) |
| `rabitq_ids_benchmark` module + `ids.py` | Python bindings | Production cluster-ID conversion helper |

No additional production dependencies are introduced. Core/FastScan benchmarks support
OpenMP OFF. Python benchmarks use the existing Python/NumPy/pybind11 environment and
are available only with `RABITQ_BUILD_PYTHON_BINDINGS=ON`. The helper module is not installed
in the package. `ctest` smoke tests verify functionality, never shared-host speed thresholds.
The CI `Benchmark build and smoke` job builds these targets on Ubuntu, including
the Python helper, and runs the registered small cases without external datasets.

## Build and run

```bash
cmake -S . -B build-hotpaths -DCMAKE_BUILD_TYPE=Release \
  -DRABITQ_BUILD_BENCHMARKS=ON -DRABITQ_BUILD_SAMPLES=OFF \
  -DRABITQ_ENABLE_NATIVE_OPTIMIZATION=OFF
cmake --build build-hotpaths --parallel
ctest --no-tests=error --test-dir build-hotpaths -R 'Hotpath|Facade' --output-on-failure
```

Set both `RABITQ_BUILD_INDEX=OFF` and `RABITQ_BUILD_FASTSCAN=OFF` for pure core.
For the Python helper, additionally enable bindings and select your existing interpreter
with `Python_EXECUTABLE` and its `pybind11_DIR`, as described in
[development setup](../../docs/development/checks.md#static-analysis). Multi-configuration generators need
`--config Release`, `ctest -C Release`, and the `Release/` executable subdirectory.

Examples (from the repository root):

```bash
# dim rows threads iterations repetitions mode
./build-hotpaths/benchmarks/hotpaths/rabitq_core_hotpaths 64 4096 1 1024 3 encode
./build-hotpaths/benchmarks/hotpaths/rabitq_core_hotpaths 128 1 1 2000000 5 l2

# dim batches repetitions standard|hacc: one batch contains 32 vectors
./build-hotpaths/benchmarks/hotpaths/rabitq_fastscan_hotpaths 128 50000000 3 hacc

# Prepare once; both versions must load the same file. The writer appends .hnsw.
./build-hotpaths/benchmarks/hotpaths/rabitq_load_hotpaths prepare "$TMPDIR/centroids" 128 16384 1
./build-hotpaths/benchmarks/hotpaths/rabitq_load_hotpaths load "$TMPDIR/centroids" 128 16384 7

# path dim clusters base_n add_n repetitions single|routed; path receives the base index
./build-hotpaths/benchmarks/hotpaths/rabitq_ivf_add_hotpaths "$TMPDIR/ivf-add" 64 8 256 16 3 routed

python benchmarks/hotpaths/ids.py --module-dir build-hotpaths/python_bindings
```

Use a task-specific writable `TMPDIR`. `prepare` reuses and validates an existing
fixture instead of replacing it. It rejects a file whose centroid contents do not match
the deterministic input. Original production indexes are not benchmark fixtures.

## Timing and correctness contract

`rabitq_ivf_search_hotpaths` measures batched search against a previously built
IVF index and reports Recall@10 using external `.fvecs` queries and `.ivecs`
ground truth for the index metric. For each query, it counts matches among the
first ten ground-truth IDs, ignoring `-1` padding, divides by the number of valid
IDs, and averages across queries. Each row must have at least one valid ID.
The report includes the stored metric and rotation seed (`unknown` for older
indexes without a saved seed). Build the index once and
use the same file in both revisions. For example, with a 4096-cluster GIST1M index:

```bash
./build-hotpaths/benchmarks/hotpaths/rabitq_ivf_search_hotpaths \
  gist.index gist_query.fvecs gist_groundtruth.ivecs 64 64 1 5 1000
```

The last five arguments are batch size, `nprobe`, threads, repetitions, and maximum
query count. Sweep batch sizes 1, 8, 64 and 1000, and include `nprobe` near the
cluster count. Loading, warmup, output hashing and recall calculation are outside
timing; rotation, centroid routing and scanning are included. Use `compare.py`
below to alternate revisions and check matching result fingerprints. Record the
index's training settings, storage bits and routing initializer alongside the
dataset, CPU, compiler, ISA and thread settings. The timing sweep uses external
data. When Python is available, CTest checks the report with small saved indexes.

- IVF add verifies the expected point counts and samples new points' self-neighbors
  outside the timed call, in addition to comparing output hashes across repetitions.
- Inputs use an LCG with seed 42 (query/centroid seed 91 where applicable; IVF add uses
  seed 91 for added points and seed 7 for centroids), metric L2. IVF add fixes the
  rotation seed at 42, so its hashes match across processes.
  Dimensions for encoding/scoring are multiples of 32. Use 64, 128 and 960 dimensions;
  encoding rows 32/4096 and threads 1/4 retain the cases from the original investigation.
- Core encoding times the existing serial template at one thread and OpenMP template
  above one thread. It includes scratch reuse and encoder scheduling, excludes input/output
  allocation, and verifies serial/parallel code and factor hashes before timing.
- L2 checks a float64 reference with absolute tolerance `2e-6 * dim`. Results are stored
  per row; this benchmark includes those stores and is not an isolated instruction latency.
- FastScan repeatedly scores one 32-vector batch in cache. It checks generic correction
  within `2e-6 * dim`, reports one-bit filtering RMSE and recall@10 against float64 L2,
  and hashes estimated distances, lower bounds and inner products. The query uses three
  extra bits for preparation, but this benchmark times only the one-bit filter, not reranking.
- Loading times `load` only, including its allocations and validation. Initial constructor,
  destructor, centroid verification and reference search are outside timing. The first
  untimed load warms the filesystem cache. Each subsequent load verifies every centroid
  and hashes the same eight search results.
- Python times conversion with its owned output and Python call overhead, for native
  uint32 and int64 arrays. It excludes input generation and prints the helper's path/hash.
  Its `hash` column is only the returned final ID, not a full-array correctness proof;
  the binding regression tests provide boundary coverage. It does not measure full builds.
- C++ results are hashed outside timing; each case has one untimed warmup. IPO is disabled
  for these targets; do not inject manual LTO flags. Do not run builds/profilers during timing.

Use an identical compiler, Release flags, ISA policy, inputs, affinity and thread placement
for before/after. Native tuning is optional for local experiments and must be identical on
both sides; portable correctness validation uses native OFF. Record CPU, compiler/version,
flags, revisions, OpenMP settings and NUMA policy. Pin memory as well as CPU **before loading**
on NUMA hosts. Available ISA metadata does not prove all backends executed.

## Public-class driver

`facade/` times `IvfIndex`, `HnswIndex` and `SymqgIndex` through their public headers only,
so the same source builds against any installed release from 0.9 on. That keeps driver
differences out of release-to-release comparisons. In the source tree it is built as above,
at `build-hotpaths/benchmarks/hotpaths/facade/rabitq_facade_benchmark`. It also builds
standalone against an install prefix with the library's own compiler and Release flags:

```bash
cmake -S benchmarks/hotpaths/facade -B "$TMPDIR/driver-0.9" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$TMPDIR/install-0.9"
cmake --build "$TMPDIR/driver-0.9"
```

Arguments are `--name value` pairs after a command and an index kind (`ivf`, `hnsw` or
`symqg`); unknown names are errors. Every build takes `--metric` (`l2`, `ip` or `cosine`),
`--threads` and `--seed`.

```bash
driver=build-hotpaths/benchmarks/hotpaths/facade/rabitq_facade_benchmark
# Build and save: IVF from given centroids and assignments (or --clusters N to train),
# HNSW with --nbits/--clusters/--M/--ef-construction,
# SymphonyQG with --nbits/--degree/--ef-construction.
$driver build ivf --base gist_base.fvecs --output gist.ivf \
  --centroids gist_centroids_4096.fvecs --cluster-ids gist_clusterids_4096.ivecs \
  --nbits 5 --routing flat --seed 42 --threads 16
# Search: --nprobe for IVF, --ef for graphs.
$driver search ivf --index gist.ivf --queries gist_query.fvecs \
  --truth gist_groundtruth.ivecs --batch 1 --nprobe 64 --threads 1 --reps 7 \
  --base gist_base.fvecs --latency lat.csv --results res.csv
$driver load ivf --index gist.ivf --reps 5
```

- `--seed` defaults to 42; `none` lets the library draw one. Centroids must have the base
  dimension. A build prints the time of `set_centroids` plus `add` (not `save`) and a hash
  of the saved file.
- Search reports k=10 for every query. It loads the index and inputs, then searches the
  first 20 queries, or one full batch if larger, untimed as warmup (`--max-queries` limits
  the total). Each repetition times the search calls only: rotation, routing and scanning.
  With batch size 1 every query is one call; a batch size that does not divide the query
  count leaves a smaller last call.
- Each row gives the call count, the nearest-rank call latency p50/p99 and the maximum, and
  on Linux the user-mode CPU cycles of the process and its threads, counted only around the
  timed calls. The header says whether `perf_event_open` was refused; then, and for a
  repetition in which the counter was multiplexed, the column is `-1`. Idle OpenMP workers
  that spin between calls also add cycles, so compare cycles with one thread or
  `OMP_WAIT_POLICY=passive`.
- `--latency` keeps every call's time in nanoseconds for every repetition. `--results`
  writes one line per query: its number, ten IDs and ten distances as hexadecimal floats,
  so results can be compared bit for bit. The hash covers the same IDs, then the same
  distances, of every query, and must match across repetitions.
- Recall@10 counts the valid IDs among the first ten ground-truth columns that appear in
  the results, divided by their number. With `--base`, a tie-aware Recall@10 also counts
  any returned point whose exact distance (float64, squared L2, negative inner product or
  negative cosine) is within a relative 1e-6 of that of the last of those valid IDs, so two
  correct answers that break exact ties differently score the same. It reads only the
  needed base rows, after timing.
- Load times `load` of the whole index; an untimed first load warms the file cache.

`FacadeBenchmarkSmoke` builds all three indexes on synthetic data. It checks that IVF
results are identical for one query per call, batches of 16 (with a last call of 8) and
40, and two workers; that the hash and the call statistics match `--results` and
`--latency`; that `--nprobe`, `--ef` and `--max-queries` take effect; and both recalls
against an independent computation on duplicated points, with padded ground truth and
with ties broken differently from the index. It does not show that `--threads` took
effect, which only timing could.

## Alternating comparisons and retained evidence

`compare.py` runs commands without a shell, alternates process order, compares CSV output
fingerprints, and saves every stdout/stderr file plus status, medians and a paired summary.
It requires a new output directory so earlier failures are not overwritten. For example:

```bash
python benchmarks/hotpaths/compare.py \
  --before './before/benchmarks/hotpaths/rabitq_fastscan_hotpaths 128 50000000 3 hacc' \
  --after './after/benchmarks/hotpaths/rabitq_fastscan_hotpaths 128 50000000 3 hacc' \
  --pairs 3 --output "$TMPDIR/hacc-comparison" \
  --notes 'before/after revisions; CPU; compiler/version; flags; threads=1; CPU/memory binding'
```

Launch the runner under your host's CPU/memory binding tool; children inherit its placement.
The notes are required protocol metadata, not automatic verification of NUMA placement.
Review quality metadata and individual repetitions alongside medians.

- Omit `--after` for an A/A run, which alternates the `--before` command with itself to
  measure the host's spread.
- `{output}` in a command becomes that run's evidence prefix, such as `.../pair-0-before`,
  so `--latency {output}.latency --results {output}.results` keeps each run's raw files.
- A hash difference does not stop the comparison. Each differing pair is recorded with the
  first differing CSV row. When both runs wrote `{output}.results`, it also lists every
  differing query and those whose results are compatible with a tie: the reported distances
  are bit-identical position by position, and, grouping positions by distance, every group
  holds the same IDs on both sides except the group of the tenth distance. Swapped or
  replaced IDs at different distances, repeated IDs, unsorted distances and padding other
  than `-1` with infinity are not compatible. This is a result-level check
  only: reported distances of quantized indexes are estimates, and whether a query met a
  real tie, such as equal centroid distances in routing, has to be diagnosed query by query.
  Such a run exits with status 4. A difference does not by itself prove a numerical bug
  across different compilers or ISAs, and matching hashes do not establish correctness
  either. A failed command still stops the run.
- `summary` in `results.json` gives, per operation and valid pair, each side's median over
  repetitions, the after/before ratio, the user-cycle ratio when both sides have cycles in
  every repetition, and the call p50/p99 (medians) and max. Then it gives `valid_pairs`,
  the median, range and number of slower pairs, and `cycles_pairs`, the number of pairs
  with a cycle ratio, which the cycle median and the count of pairs with more cycles use.
  `medians_ns` pools the repetitions of valid runs only.
- `results.json` records the sha256 of both executables (the first word of each command, so
  start commands with the benchmark binary and launch `compare.py` itself under `numactl`),
  the OpenMP and BLAS environment, each run's `#` metadata lines and copies of
  `--provenance` files (build records). `--host-command` keeps that command's output before
  and after every run.
- A run is marked invalid, and its pair left out of `summary`, when the one-minute load
  average exceeds `--max-load`, a `--pinned-cpus` CPU was busier than `--max-busy` (default
  10%) during the `--idle-window` (default 1 s, recorded) before the run, or a
  `--sibling-cpus` CPU was busier then or during the run. A CPU whose counters did not
  advance, because the window or the run was shorter than about 10 ms (the `/proc/stat`
  resolution), also makes the run invalid; CPUs missing from `/proc/stat` are an error.
  The tool does not check that the listed siblings are the real SMT siblings, and during
  the run it watches only the siblings, not the pinned CPUs. Invalid runs keep all their files. The
  load average includes the benchmark's own earlier runs, about T(1 - e^(-D/60)) for T
  threads running D seconds, so set `--max-load` above that. When an operation has fewer
  valid pairs than `--pairs`, the status is `insufficient` and the exit status 3; a
  mismatch takes precedence with 4. Exit status 2 is a usage error, which writes no
  `results.json`.

Retain failed runs, report regressions, and do not infer index QPS gains from these
microbenchmarks.
