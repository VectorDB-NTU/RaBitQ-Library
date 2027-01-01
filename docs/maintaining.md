# Maintainer reference

For your first contribution, see [Contributing to RaBitQ](../.github/CONTRIBUTING.md).
This reference describes CI routing and release maintenance.

## Checks selected by changed files

CI starts a small changed-file check on each push or pull request, then runs
only the affected job groups:

| Changes | Checks |
| --- | --- |
| Files under `docs/` only | Documentation build; no C++ or Python builds; the documentation summary is always emitted |
| Markdown outside `docs/` (`README.md`, `AGENTS.md`, `tests/README.md`, `.github/*.md`) | No checks |
| `docs/docs/quick_start.md`, `text_embeddings.md`, `clustering.md` and `index/{hnsw,ivf,qg}.md` | Documentation build plus the Python source-install jobs; both jobs run the pages' Python blocks |
| `docs/python_api.py`, the hook behind the Python API reference | Documentation build and Python lint |
| Issue forms/configuration and CODEOWNERS | No C++/Python builds |
| `benchmarks/core/`, `benchmarks/hotpaths/` code/build files | Ubuntu benchmark build and bounded smoke tests; C++ formatting or Python lint as applicable, without the wheel/platform matrix for benchmark-only edits |
| `.github/workflows/test.yaml` | C++ checks, ShellCheck, Python quality (including summary-job tests), benchmark smoke, and the consumer ISA probe |
| Known root benchmark Python scripts | Python lint and dataset-independent benchmark protocol tests; no index or wheel builds |
| `tests/python/test_benchmark_protocol.py` | Python lint and benchmark protocol tests; no index or wheel builds |
| `.github/workflows/docs.yml` | Documentation build and Python quality checks for workflow regression tests |
| `.github/workflows/pr-labels.yml` | Python quality, including metadata-classification regression tests |
| `.github/workflows/prune-ccache.yml` | Python quality, including the cache selection tests |
| `.github/workflows/rerun-unassigned.yml` | Python quality, including the re-run decision tests |
| `.github/workflows/weekly.yml` | Python quality; run the workflow by hand to test it |
| `.github/release.yml` | Python quality, including release-category compatibility tests |
| `.github/workflows/release.yml` | Python quality and wheels |
| `.github/workflows/python.yml` | Python quality and Python source-install jobs |
| `.clang-format` | C++ formatting only |
| `.clang-tidy` | clang-tidy only |
| `sample/run_cpp.sh`, `sample/run_python.sh` | ShellCheck, including these runners |
| `tests/core_consumer/`, `tests/fixtures/core_api_v1/` | C++ checks; the frozen v1 fixture is excluded from formatting |
| `tests/core_consumer/run.cmake`, `scripts/check-format.sh`, `scripts/check-tidy.sh` | Their usual checks, plus Python quality to run their failure-path regression tests |
| C++ headers or library sources | C++ formatting, clang-tidy, platform tests, sanitizers, consumer build, Python builds/wheels, and the consumer ISA probe |
| C++ tests or examples | C++ formatting and platform tests; no clang-tidy. Index/clustering-only sources, tests and examples skip the core/FastScan consumer matrix |
| `tests/allocation/`, `tests/failures/` | C++ formatting and platform tests, including sanitizer and allocation-failure coverage; no Python builds or wheels |
| Compiled Python bindings | C++ formatting and clang-tidy, plus Python builds and wheel tests |
| Python type stubs (`python_bindings/*.pyi`) | Python lint, builds, wheels and the C++ benchmark build, plus the documentation build, which renders them as the [Python API reference](docs/api/indexes.md) |
| Python tests | Python lint and the source-install jobs, which run the full Python suite; no wheels |
| `tests/python/test_wheel_*.py`, `tests/python/test_package_licenses.py` | Python lint, source-install jobs, and wheel tests |
| `tests/test_mypy.py`, `tests/test_pyright.py` | Python lint and source-install jobs; no wheels |
| `tests/python/test_cpp_clustering_examples.py` | Python lint and C++ checks; examples run in the Ubuntu job |
| `tests/python/conftest.py` | Python lint, C++ checks, and Python builds/wheels |
| `sample/python/` | Python lint and source-install jobs, including the example, notebook and comparison tests; no wheels |
| Python automation under `.github/scripts/` | Python lint and the automation tests |
| CI routing: `.github/scripts/ci_changes.py`, `test_ci_changes.py`, `.github/workflows/changes.yml` | Python lint and the automation tests, plus the checks of other changed workflow or lint files; everything if the same change contains code, tests or build files |
| Root `CMakeLists.txt` or `cmake/` | C++ tests and clang-tidy, the C++ benchmark build, Python builds/wheels, and the consumer ISA probe (build flags and the installed header set feed it) |
| `scripts/check-consumer-isa.sh`, `scripts/consumer_isa/` | The consumer ISA probe; ShellCheck for the script, Python lint for the checker, probe list and unit tests |
| `tests/CMakeLists.txt` | C++ platform tests and the core/FastScan consumer matrix; no formatting, clang-tidy or Python builds |
| `pyproject.toml` | Python lint, builds, wheels, and the C++ benchmark build; no other C++ checks |
| Shell scripts | ShellCheck and any check driven by the changed script |

See [CI coverage](../tests/README.md#ci-coverage) for full-suite versus smoke-test
ownership, dedicated FAISS comparisons, and emulated SIMD checks.

The optional include-cleaner report is available through
`./scripts/check-includes.sh`; CI does not run it. Shared
headers still trigger broad regression suites; CI does not infer
individual test dependencies from C++ function changes. Unknown paths run all
checks. Retired example paths are recognized when deleted: `example.sh` and
`example_py.sh` select ShellCheck; `python/ivf.py` and `python/utils/io.py` select
the source-install jobs. Other unrecognized paths keep the full fallback.
Pushes compare the complete pushed range; pull requests compare against
their base. Renames and deletions are included. Relevant jobs also run if
change detection fails, so a detection error cannot silently waive a check.

Every Linux and macOS build job in the `Test` workflow that compiles the library with
native tuning disabled uses `ccache` through CMake's compiler launcher, set up by
`.github/actions/setup-ccache`. The C++ static analysis job, the two `Consumer ISA probe`
jobs and the wheel builds do not use it.
Every run restores the newest cache saved from `main` for its per-configuration key,
so unchanged translation units are not recompiled. Only pushes to `main` save, in the
job's final `.github/actions/save-ccache` step, so pull requests add no compiler cache
to the repository's cache quota. After each `Test` run of a push to `main`,
`Prune compiler caches` deletes all but the newest cache of each configuration. Identical compilations within one job also
reuse each other's output.
The native-tuned `Ubuntu` job has no compiler cache: ccache keys `-march=native`
literally, so objects built for one runner's CPU could otherwise be restored on a
runner without those instructions. Windows builds with Visual Studio, which does not
support compiler launchers.
The `Consumer ISA probe` jobs cache the files unpacked from the pinned LLVM release under
the release archive's SHA-256 and, unlike the compiler caches, save that cache from pull
requests too: it is the same for every commit, and a pull request can only restore caches
saved by its own runs, its base branch or `main`. Until a push to `main` has saved it, the
first run of every pull request therefore misses and saves that pull request's own copy,
about 117 MB, which counts toward the quota.

The C++ change selection has a separate `cpp_core` output for the core/FastScan
consumer matrix. Paths that only affect ANN indexes or clustering, such as
`src/index/`, index/clustering headers and tests, the installed index consumer and
the index examples, select the other C++ checks but not that matrix.

`Native Apple Silicon C++` is the only macOS job of the `Test` workflow, because macOS
runners are scarce. It also runs the macOS core/FastScan consumers for both OpenMP modes,
in steps that follow `cpp_core`, so `Core and FastScan validation` covers the Linux and
Windows consumers only.

Numerical reference suites have one owner per compiler/platform and OpenMP mode.
The full C++ jobs own OpenMP ON references; component consumer jobs retain their
build/install/header/symbol checks without rebuilding those suites. OpenMP OFF
runs the combined core/FastScan reference suite in the FastScan producer only.
One Linux x86-64 and one Linux ARM64 job check both OpenMP modes; Windows uses one job per
mode. Each job checks its partitions in separate steps, which run even if an earlier one
failed. Compile-failure tests run in one full C++ job per compiler (see
[CI coverage](../tests/README.md#ci-coverage)).
The `add_subdirectory` and FetchContent source integrations run
for both OpenMP modes on the GCC Ubuntu partition and on the MSVC core OpenMP ON
partition, in the OpenMP ON Windows job; the other partitions pass `-DRABITQ_INTEGRATIONS=PACKAGE` and check only
the relocated installed package, so every compiler/platform and OpenMP mode still
consumes the installed package.
`C++ static analysis` runs the complete configured library/binding compilation
database in one job.

Windows wheels build one CPython ABI per runner, because one job for all ABIs
would be the longest check in a pull request; the other platforms build their ABIs
sequentially in one job. Every platform has a summary check. Pull requests build the
oldest and newest supported ABIs, except on macOS, where they build only the newest.

Pull requests also cache the OpenMP runtime that macOS wheels bundle, keyed by the
Homebrew formula version, the build script and `pyproject.toml`. The weekly run saves
the copy on `main` that all pull requests share. Only pull requests restore it: releases
and manual runs build the runtime from source.

Changes to Python tests or examples build no wheels, so they need no macOS runner. The
source-install jobs run the same Python suite as the wheel jobs, on Linux and Windows
with Python 3.11. `Python Windows x86-64 (VS 2026)` is skipped, which satisfies its
required check, on pull requests that build wheels: the Windows wheel jobs then compile
the same sources and run the same suite. macOS, Linux ARM64 and Python 3.15 test such a change with the next
pull request that selects wheels, and before a release is published.

Releases and manual wheel builds always run the full wheel build. A routing edit
chooses the checks of its own pull request, so a routing error could hide a check that
code in the same change needs; such a mixed change therefore runs everything. A routing
edit alone runs the automation tests, which check the path rules and that every group
reaches the jobs that use it: running every job would show neither. After an already
released version reaches `main`, a push containing routing edits avoids repeated
platform builds only when all accompanying files select at most Python quality,
ShellCheck, and documentation checks under the normal path rules. Python lint and
selector tests always run in this case, and any accompanying shell checks are retained. For
example, routing plus `scripts/check-python.sh` runs Python quality and ShellCheck;
routing plus library code, build configuration, wheel-related inputs or unknown
paths keeps the full selection. An untagged version on `main` still forces full C++ and Python CI,
even for a subsequent docs-only commit, before automatic publishing can proceed.

## Benchmark smoke coverage

`Benchmark build and smoke` uses one Ubuntu runner with benchmarks enabled,
ordinary unit tests and samples disabled, native optimization disabled, and Python
bindings enabled for the ID-conversion helper. It builds the targets and runs
only their registered small CTest cases, with a 60-second per-test timeout.
No dataset download, timing threshold, or performance comparison is run.

The job also runs for shared library sources/headers, root/CMake build settings,
Python bindings/package configuration, and changes to the Test workflow. Other
unrecognized benchmark paths retain conservative full selection. All benchmark
Python scripts are included in Python lint. Known root Python drivers and their
protocol tests select the existing `Python formatting and linting` job, which
also runs `tests/python/test_benchmark_protocol.py` with NumPy and pytest. These
tests need no native package build, external dataset, or baseline installation.
This is Linux build/functionality coverage, not a performance result or proof of
every SIMD backend executing.

## Documentation and concurrency gates

The documentation workflow runs on every PR and main push. On PRs, its changed-file
output selects the strict MkDocs build for documentation changes; manual runs
also build. Every main push builds and deploys, so a run cancelled by a newer
push cannot leave the site behind main. `Documentation validation` always
reports a result, accepting a skipped build only when change detection succeeded
and did not select docs.
Selected build failures, cancellations, and unexpected skips fail this summary.
Only successful push builds can deploy the documentation.

`Documentation validation` is one of main's required status checks. Do not require
the conditional `Build documentation` job or a workflow filtered out by paths:
missing check names can leave unrelated PRs pending.

Test and Python workflow concurrency groups use the PR number, so unrelated
forks using the same branch name do not cancel each other. Push runs keep their
commit-specific groups, and release serialization is unchanged.

## Matrix summary checks

`Clang validation`, `Core and FastScan validation`, `Consumer ISA probe`, and
`Python validation` provide stable check names for the corresponding matrices.
`Consumer ISA probe` covers the per-compiler jobs `Consumer ISA probe (gcc)` and
`Consumer ISA probe (clang)`. `Python validation`
covers the Linux Python 3.11 source-install job; the release wheel jobs build and fully
test the oldest and newest ABIs on pull requests, macOS only the newest. Windows Python and wheel
checks retain their separate gates. They run even when a dependency fails or is
skipped. A successful matrix passes. A skipped matrix passes only when change
detection succeeded and explicitly selected no checks for that matrix
(`cpp`, `cpp_core`, `consumer_isa` or `python_build`); failure, cancellation,
or an unexpected skip fails the summary. If detection fails, the existing
fallback runs the matrix and its success is required.

`Python validation` also covers the FAISS comparison run in the Linux 3.11 job.

Main's required status checks name these summaries, not the expanded matrix jobs:
a skipped matrix does not emit the expanded names, which would leave
documentation-only PRs waiting indefinitely. The summaries do not cover unrelated
jobs, which stay required by their own names. Workflow definitions do not update
the `main-2` repository ruleset: when a required job is added or renamed, update the
required checks to match, keeping the other contexts and their integration IDs.
`gh api repos/VectorDB-NTU/RaBitQ-Library/rules/branches/main` lists them.

## Weekly checks

Two scheduled runs on `main` cover what pull requests leave out. Neither can publish:

| Workflow | Time (UTC) | Checks |
| --- | --- | --- |
| `Release wheels` | Sunday 03:17 | Builds and tests the wheels of every supported Python version on all four platforms, on current runner images and dependencies, and saves the macOS OpenMP build that pull requests reuse |
| `Weekly checks` | Sunday 02:17 | The full C++ suite, including IVF-SSD, with Clang's ASan/UBSan, and the [ThreadSanitizer](../tests/README.md#threadsanitizer) concurrent search and IVF-SSD tests |

They do not gate merges or releases; GitHub notifies the person who last edited the
schedule when one fails. Start either from the Actions page with **Run workflow** to
repeat it. GitHub disables schedules after 60 days without repository activity.

## Jobs that never get a runner

GitHub cancels a job that no hosted runner picks up within about 15 minutes; this has
only happened to macOS jobs. `Re-run unassigned jobs` starts when a `Test` or
`Release wheels` run fails and re-runs its failed jobs, up to 8 times (about two
hours). It acts only when every unsuccessful job was cancelled with GitHub's "not
acquired by Runner" annotation, apart from summary jobs that repeat such a result: any
other failure or cancellation in the same run leaves the run alone. It covers pull
requests, whose commit must still be the head of an open pull request because a re-run
would cancel a newer run, `Test` on `main`, and the weekly wheels. It never re-runs a `Release wheels` run
that can publish.

The workflow uses `actions: write` and runs the script of the default branch; it never
checks out the tested commit. `.github/scripts/rerun_unassigned.py` holds the decision.
A change to it takes effect after merging into `main`.

## Publishing a release

Before merging a version bump, run the
[downstream compatibility checks](development/performance.md#downstream-compatibility-validation)
and record results and any unresolved failures or missing coverage in the release PR
or issue. These manual checks are not enforced by the automatic publishing workflow.

Update the stable `X.Y.Z` version in both `pyproject.toml` and `CMakeLists.txt`, the
`GIT_TAG` of the C++ quick start in `README.md`, and
the install pins and clone commands in the user documentation (`docs/docs/installation.md`,
`quick_start.md`, `cpp_integration.md` and `index.md`; search `docs/docs` and `README.md`
for the previous version), add a one-line README news entry (keep the three most recent) and, for releases
with user-facing notes, a short `docs/docs/releases/X.Y.Z.md` page listed under its
`X.Y` group in the `docs/mkdocs.yml` release-notes navigation (a new `X.Y` group moves the
previous one into `Earlier versions`),
and merge into `main`. Merge a release pull request from a release branch with a merge
commit, so that the tag contains the branch's own commits; frozen fixtures name their
source commit. Once the `Test` and
`Python Wheel` workflows succeed for the same commit, `Release wheels` checks
whether that version is newer than the existing release tags. It then builds
and tests the release wheels, pushes `vX.Y.Z` at that tested commit, publishes
to PyPI, and creates a GitHub Release with generated notes and wheel assets.
Runs triggered while either workflow is still running or has failed end without
building; that is expected. If a job fails on the version-bump commit for a reason
unrelated to the change, rerun the failed jobs: their success triggers `Release wheels`
again. `Test` jobs that never got a runner are [re-run automatically](#jobs-that-never-get-a-runner);
the jobs of `Release wheels` itself are not. A later successful commit can also
release an untagged version. Ordinary commits with an already released version do not
publish again. Keep published tags unchanged; each release gets a new tag.

The workflow uses the repository token to create tags and the existing `pypi`
environment with Trusted Publishing for PyPI. Repository tag rules apply, and the
`pypi` environment requires a reviewer's approval: after the tag is pushed,
`Publish wheels to PyPI` waits until a reviewer approves the deployment under
**Review deployments** in the run. Publishing runs in the same
workflow as tag creation; it does not depend on a bot-created tag triggering
another workflow.

This automatic path is the only way to publish, so every release is a tested commit on `main`. Pull
requests, the weekly run and **Run workflow** only build wheels. To recover a
partial release, rerun the failed release jobs within 30 days: existing tags must still
point to the tested commit, and already uploaded PyPI files are skipped.

Do not create `v*` tags or GitHub Releases by hand. Pushing a tag publishes nothing, and
the tag cannot be moved or deleted. A tag on another commit, or a tag that already has a
GitHub Release, makes the workflow skip that version, and a tag with a higher version also
blocks every lower one. A tag on a commit from before this rule still starts that commit's old release
workflow; do not approve its `pypi` deployment.

From the repository root, using your activated project Python environment,
validate automation changes locally with the commands below. The workflow contract
tests parse workflows with PyYAML, which the Python quality job installs alongside
Ruff; install it in your environment if it is missing. The label classifier tests
also need Node.js on `PATH`.

```bash
ruff format --check .github/scripts
ruff check .github/scripts
python -m unittest discover -s .github/scripts -p 'test_*.py'
```

## Pull request labels and release notes

GitHub generates categorized release notes from merged pull requests using
[the release configuration](../.github/release.yml). The
[classification workflow](../.github/workflows/pr-labels.yml) reads the current
PR title when a PR is opened, edited, reopened, or marked ready for review:

| Title prefix | Automatic label | Release note category |
| --- | --- | --- |
| `feat:` | `release:added` | Added |
| `fix:` | `release:fixed` | Fixed |
| `perf:` | `release:performance` | Performance |
| `docs:` | `release:documentation` | Documentation |
| `ci:`, `build:` | `release:build` | Build and CI |
| `deps:` | `release:dependencies` | Dependencies |
| `chore:`, `refactor:`, `test:`, `style:` | `release:maintenance` | Maintenance |

Use lowercase prefixes, a space after the colon and a nonempty summary, for example
`fix(ivf): update only affected clusters`. A scope and a `!` marker before the
colon are optional. The marker does not change the category or authorize a
breaking change; compatibility decisions still follow the project rules.
Add the manual label `release:breaking` to a merged breaking change: its category,
Breaking changes, comes first, so the PR is listed there instead of under its
automatic category.
For dependency-only changes, use `deps:` rather than `chore(deps):`.

The workflow creates its repository labels as needed and updates only the
listed `release:*` labels. Renaming a PR replaces its old automatic category;
other labels are preserved. Unrecognized titles produce a workflow warning and
clear any previous automatic category. They do not block a contribution.
Before merging, check the title and resulting label, especially for mixed changes.

Manual labels are also recognized: `enhancement`, `bug`, `documentation`, `python`,
and `dependencies`. They map to Added, Fixed, Documentation, Python, and Dependencies,
respectively. Performance and Build and CI have only their `release:*` labels. If labels match several categories, the first matching category
in the release configuration wins; keep manual and automatic labels consistent.
PRs without a matching label appear under `Other changes`. Labels `duplicate`
or `invalid` exclude a PR from release notes.

The classifier uses `pull_request_target` so fork PRs can be labeled. It reads
GitHub metadata only and never checks out or executes PR code. Keep PR titles
as data; never interpolate them into executable workflow expressions.
Local classifier tests execute the workflow's JavaScript with Node.js and mocked
GitHub APIs through the automation unittest command above.

The workflow becomes active after merging into the default branch. It does not
backfill historical PRs or update published releases. Before a version-bump PR
is merged, review the upcoming PR labels and prepare any user-facing highlights:
automatic categories organize the PR list but do not write a release summary.
