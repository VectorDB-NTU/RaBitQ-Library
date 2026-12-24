"""Select CI job groups from the complete push or pull-request diff."""

import json
import os
import subprocess
import tomllib
from pathlib import Path

GROUPS = (
    "cpp",
    "cpp_core",
    "cpp_format",
    "cpp_tidy",
    "python_quality",
    "python_build",
    "shell",
    "wheels",
    "benchmarks",
    "docs",
    "consumer_isa",
)

CPP_SUFFIXES = (".c", ".cc", ".cpp", ".h", ".hpp")

# Core and FastScan consumer builds exclude ANN indexes, clustering and their tests.
# Anything not listed here keeps those consumer checks selected.
INDEX_ONLY_PREFIXES = (
    "include/rabitqlib/clustering/",
    "include/rabitqlib/index/",
    "include/rabitqlib/third/hnswlib/",
    "src/clustering/",
    "src/index/",
    "tests/consumer/",
    "tests/integration/",
    "tests/unit/rabitqlib/clustering/",
    "tests/unit/rabitqlib/index/",
)
CORE_SAMPLE_PREFIXES = ("sample/cpp/core/", "sample/cpp/fastscan/")
INDEX_ONLY_TESTS = frozenset(
    (
        "tests/failures/construction_failure_test.cpp",
        "tests/failures/hnsw_add_allocation_test.cpp",
    )
)


def selects_core(path):
    """Whether a C++ change can affect the core and FastScan consumer builds."""
    if path.startswith(INDEX_ONLY_PREFIXES) or path in INDEX_ONLY_TESTS:
        return False
    return not path.startswith("sample/cpp/") or path.startswith(CORE_SAMPLE_PREFIXES)


BENCHMARK_PYTHON_PATHS = frozenset(
    f"benchmarks/{name}.py"
    for name in (
        "build_indexes",
        "download_datasets",
        "plot_results",
        "query_index",
        "reproduce",
        "run",
        "run_kmeans",
        "run_sweeps",
        "update_indexing",
    )
)

# tests/python/test_quick_start.py and test_guide_examples.py execute the
# Python blocks of these pages, so a page edit runs the Python source installs.
EXECUTED_DOC_PAGES = frozenset(
    (
        "docs/docs/quick_start.md",
        "docs/docs/text_embeddings.md",
        "docs/docs/index/hnsw.md",
        "docs/docs/index/ivf.md",
        "docs/docs/index/qg.md",
        "docs/docs/clustering.md",
    )
)

# These check a repaired wheel, or configure every Python test. Other Python tests and
# examples run in the source-install jobs, which need no macOS runner.
WHEEL_TESTS = frozenset(
    (
        "tests/python/conftest.py",
        "tests/python/test_package_licenses.py",
        "tests/python/test_wheel_linux_arm64.py",
        "tests/python/test_wheel_macos.py",
    )
)

# These choose the checks of their own change. Alone they need only the routing and
# workflow contract tests; with code in the same change, everything runs, so that a
# routing error cannot hide the checks that the code needs.
SELECTION_PATHS = frozenset(
    (
        ".github/scripts/ci_changes.py",
        ".github/scripts/test_ci_changes.py",
        ".github/workflows/changes.yml",
    )
)
# Avoid repeating the builds of a CI-only change after it reaches an already released
# main branch: its pull request ran them.
CI_ROUTING_PATHS = SELECTION_PATHS | {".github/workflows/test.yaml"}
LIGHTWEIGHT_GROUPS = frozenset(("python_quality", "shell", "docs"))


def classify(paths):
    selected = set()
    if any(path in SELECTION_PATHS for path in paths):
        # Workflow files hold no code to check, so their own rules below are enough.
        code = [
            path
            for path in paths
            if path not in SELECTION_PATHS and not path.startswith(".github/workflows/")
        ]
        if not classify(code) <= LIGHTWEIGHT_GROUPS:
            return set(GROUPS)
        selected.add("python_quality")
    for path in paths:
        if path in SELECTION_PATHS:
            continue
        if path.startswith("docs/"):
            selected.add("docs")
            if path in EXECUTED_DOC_PAGES:
                selected.add("python_build")
            if path.endswith(".py"):
                selected.add("python_quality")
            continue
        if path.endswith(".md"):
            continue
        if path == ".github/workflows/docs.yml":
            selected.update(("docs", "python_quality"))
            continue
        if path in (
            ".github/workflows/pr-labels.yml",
            ".github/workflows/prune-ccache.yml",
            ".github/workflows/rerun-unassigned.yml",
            ".github/workflows/weekly.yml",
        ):
            selected.add("python_quality")
            continue
        if path in (
            ".github/release.yml",
            "scripts/check-format.sh",
            "scripts/check-tidy.sh",
            "tests/core_consumer/run.cmake",
        ):
            # These inputs are exercised by the CI automation regression tests.
            selected.add("python_quality")
            if path == ".github/release.yml":
                continue
        if path.startswith(".github/ISSUE_TEMPLATE/") or path in (
            ".github/CODEOWNERS",
            "LICENSE",
        ):
            continue
        if path == ".editorconfig":
            return set(GROUPS)
        if path.startswith(("benchmarks/core/", "benchmarks/hotpaths/")):
            selected.add("benchmarks")
            if path.endswith(CPP_SUFFIXES):
                selected.add("cpp_format")
            elif path.endswith(".py"):
                selected.add("python_quality")
        elif path in BENCHMARK_PYTHON_PATHS:
            selected.add("python_quality")
        elif path in (
            "sample/run_cpp.sh",
            "sample/run_python.sh",
            "example.sh",
            "example_py.sh",
        ):
            # These orchestration examples are linted, not used to build CI artifacts.
            # Keep retired names for deletions in the complete push/PR diff.
            selected.add("shell")
        elif path in ("python/ivf.py", "python/utils/io.py"):
            # Retired example locations; deletions still need example coverage.
            selected.update(("python_quality", "python_build"))
        elif path.startswith("tests/fixtures/core_api_v1/"):
            # Frozen compatibility fixture; excluded from clang-format by design.
            selected.update(("cpp", "cpp_core"))
        elif path == "pyproject.toml":
            selected.update(("python_quality", "python_build", "wheels", "benchmarks"))
        elif path == "CMakeLists.txt" or path.startswith("cmake/"):
            # Build flags and the installed header set feed the consumer ISA probe.
            selected.update(
                (
                    "cpp",
                    "cpp_core",
                    "cpp_tidy",
                    "python_build",
                    "wheels",
                    "benchmarks",
                    "consumer_isa",
                )
            )
        elif path.startswith(("include/", "src/")):
            selected.update(
                (
                    "cpp",
                    "cpp_format",
                    "cpp_tidy",
                    "python_build",
                    "wheels",
                    "benchmarks",
                    "consumer_isa",
                )
            )
            if selects_core(path):
                selected.add("cpp_core")
        elif path.startswith("python_bindings/"):
            selected.update(("python_build", "wheels", "benchmarks"))
            if path.endswith((".py", ".pyi")):
                selected.add("python_quality")
                if path.endswith(".pyi"):
                    # The documentation build renders the stubs as the API reference.
                    selected.add("docs")
            elif path.endswith(CPP_SUFFIXES):
                selected.update(("cpp_format", "cpp_tidy"))
        elif (
            path.startswith(
                (
                    "tests/unit/",
                    "tests/integration/",
                    "tests/dispatch/",
                    "tests/allocation/",
                    "tests/failures/",
                    "tests/common/",
                    "tests/consumer/",
                    "tests/core_consumer/",
                    "sample/cpp/",
                )
            )
            or path == "tests/CMakeLists.txt"
        ):
            selected.add("cpp")
            if selects_core(path):
                selected.add("cpp_core")
            if path.endswith(CPP_SUFFIXES):
                selected.add("cpp_format")
        elif path == "tests/python/test_cpp_clustering_examples.py":
            selected.update(("cpp", "python_quality"))
        elif path == "tests/python/test_benchmark_protocol.py":
            selected.add("python_quality")
        elif path in ("tests/test_mypy.py", "tests/test_pyright.py"):
            selected.update(("python_quality", "python_build"))
        elif path.startswith("tests/python/"):
            selected.add("python_build")
            if path in WHEEL_TESTS:
                selected.add("wheels")
            if path == "tests/python/conftest.py":
                selected.add("cpp")
            if path.endswith(".py"):
                selected.add("python_quality")
        elif path.startswith("sample/python/"):
            selected.update(("python_quality", "python_build"))
        elif path in (
            ".github/scripts/repair_windows_wheel.py",
            ".github/scripts/test_repair_windows_wheel.py",
        ):
            selected.update(("python_quality", "wheels"))
        elif path.startswith(".github/scripts/"):
            selected.add("python_quality")
        elif path == ".github/workflows/test.yaml":
            selected.update(
                (
                    "cpp",
                    "cpp_core",
                    "cpp_format",
                    "cpp_tidy",
                    "shell",
                    "python_quality",
                    "benchmarks",
                    "consumer_isa",
                )
            )
        elif path == ".github/workflows/python.yml":
            selected.update(("python_quality", "python_build"))
        elif path == ".github/workflows/release.yml":
            selected.update(("python_quality", "wheels"))
        elif path == ".clang-format":
            selected.add("cpp_format")
        elif path == ".clang-tidy":
            selected.add("cpp_tidy")
        elif path.startswith("scripts/consumer_isa/"):
            # Probe list, allowlists, checker and its unit tests.
            selected.add("consumer_isa")
            if path.endswith(".py"):
                selected.add("python_quality")
        elif path.startswith("scripts/") and path.endswith(".sh"):
            selected.add("shell")
            if path == "scripts/build-macos-openmp.sh":
                selected.add("wheels")
            elif path == "scripts/check-python.sh":
                selected.add("python_quality")
            elif path == "scripts/check-tidy.sh":
                selected.add("cpp_tidy")
            elif path == "scripts/check-isa-symbols.sh":
                # Run by the static-analysis and installed-consumer jobs.
                selected.update(("cpp", "cpp_tidy"))
            elif path == "scripts/check-consumer-isa.sh":
                selected.add("consumer_isa")
            elif path != "scripts/check-includes.sh":
                selected.add("cpp_format")
        else:
            # Unknown inputs may affect builds; never silently skip their checks.
            return set(GROUPS)
    return selected


def git(*args):
    return subprocess.check_output(["git", *args], text=True).strip("\n")


def detect(event_name, event, ref_name):
    if event_name not in ("push", "pull_request"):
        return set(GROUPS)  # Always validate releases and manual runs.
    if event_name == "pull_request":
        base = git("merge-base", event["pull_request"]["base"]["sha"], "HEAD")
    else:
        base = event["before"]
        if not base or set(base) == {"0"}:
            return set(GROUPS)
    paths = [
        path
        for path in git(
            "diff", "--name-only", "--no-renames", "-z", base, "HEAD"
        ).split("\0")
        if path
    ]
    selected = classify(paths)
    if event_name == "push" and ref_name == "main":
        version = tomllib.loads(Path("pyproject.toml").read_text())["project"][
            "version"
        ]
        if not git("tag", "--list", f"v{version}"):
            # A docs-only fix after failed release CI must not bypass that CI.
            return set(GROUPS)
        if any(path in CI_ROUTING_PATHS for path in paths):
            companions = classify(
                [path for path in paths if path not in CI_ROUTING_PATHS]
            )
            # Reuse normal path rules: accompanying lint/support edits must keep
            # their checks, while build-related or unknown inputs remain broad.
            if companions <= LIGHTWEIGHT_GROUPS:
                return companions | {"python_quality"}
    return selected


if __name__ == "__main__":
    selected = detect(
        os.environ["GITHUB_EVENT_NAME"],
        json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text()),
        os.environ["GITHUB_REF_NAME"],
    )
    with open(os.environ["GITHUB_OUTPUT"], "a") as output:
        for group in GROUPS:
            print(f"{group}={str(group in selected).lower()}", file=output)
    print("Selected checks:", ", ".join(sorted(selected)) or "none")
