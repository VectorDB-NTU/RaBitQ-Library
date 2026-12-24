"""Regression checks for CI selection and release gating."""

import ast
import subprocess
import unittest
from pathlib import Path
from unittest.mock import patch

from ci_changes import (
    CI_ROUTING_PATHS,
    GROUPS,
    SELECTION_PATHS,
    WHEEL_TESTS,
    classify,
    detect,
)


class ChangeSelectionTest(unittest.TestCase):
    def test_benchmark_and_workflow_self_coverage(self):
        cases = {
            ".github/workflows/test.yaml": {
                "cpp",
                "cpp_core",
                "cpp_format",
                "cpp_tidy",
                "shell",
                "python_quality",
                "benchmarks",
                "consumer_isa",
            },
            "benchmarks/core/main.cpp": {"benchmarks", "cpp_format"},
            "benchmarks/core/CMakeLists.txt": {"benchmarks"},
            "benchmarks/hotpaths/fastscan.cpp": {"benchmarks", "cpp_format"},
            "benchmarks/hotpaths/common.hpp": {"benchmarks", "cpp_format"},
            "benchmarks/hotpaths/ids.py": {"benchmarks", "python_quality"},
            "benchmarks/hotpaths/compare.py": {"benchmarks", "python_quality"},
        }
        for path, expected in cases.items():
            with self.subTest(path=path):
                self.assertEqual(classify([path]), expected)
        for path in (
            "include/rabitqlib/core/api.hpp",
            "src/core/api.cpp",
            "python_bindings/bindings_common.hpp",
            "pyproject.toml",
            "CMakeLists.txt",
            "cmake/rabitqOpenMP.cmake",
        ):
            with self.subTest(dependency=path):
                self.assertIn("benchmarks", classify([path]))
        self.assertEqual(classify(["benchmarks/core/README.md"]), set())
        self.assertEqual(classify(["benchmarks/new_kernel.cpp"]), set(GROUPS))

    def test_docs_only_skip_builds(self):
        self.assertEqual(
            classify(
                [
                    "README.md",
                    ".github/CONTRIBUTING.md",
                    "docs/docs/index/usage.md",
                    "docs/mkdocs.yml",
                    "docs/requirements.txt",
                    "docs/docs/assets/img/plot.png",
                ]
            ),
            {"docs"},
        )
        self.assertEqual(classify(["README.md", "sample/python/README.md"]), set())
        for page in (
            "docs/docs/quick_start.md",
            "docs/docs/text_embeddings.md",
            "docs/docs/index/hnsw.md",
            "docs/docs/index/ivf.md",
            "docs/docs/index/qg.md",
            "docs/docs/clustering.md",
        ):
            with self.subTest(executed_page=page):
                self.assertEqual(classify([page]), {"docs", "python_build"})
        self.assertEqual(
            classify([".github/workflows/docs.yml"]), {"docs", "python_quality"}
        )

    def test_api_reference_inputs_build_the_documentation(self):
        root = Path(__file__).parents[2]
        stubs = sorted(root.glob("python_bindings/*.pyi"))
        self.assertTrue(stubs)
        for stub in stubs:
            with self.subTest(stub=stub.name):
                self.assertEqual(
                    classify([f"python_bindings/{stub.name}"]),
                    {"python_build", "wheels", "benchmarks", "python_quality", "docs"},
                )
        # The reference reads only the stubs.
        self.assertNotIn("docs", classify(["python_bindings/__init__.py"]))
        self.assertEqual(classify(["docs/python_api.py"]), {"docs", "python_quality"})

    def test_guide_example_pages_are_routed(self):
        # A page added to the guide test must also select the Python source installs.
        source = Path(__file__).parents[2] / "tests/python/test_guide_examples.py"
        for node in ast.parse(source.read_text(encoding="utf-8")).body:
            if isinstance(node, ast.Assign) and any(
                isinstance(target, ast.Name) and target.id == "GUIDE_PAGES"
                for target in node.targets
            ):
                pages = ast.literal_eval(node.value)
                break
        else:
            self.fail("GUIDE_PAGES not found in test_guide_examples.py")
        self.assertTrue(pages)
        for page in pages:
            with self.subTest(page=page):
                self.assertIn("python_build", classify([f"docs/docs/{page}"]))

    def test_python_tests_that_need_a_wheel_select_wheels(self):
        tests = Path(__file__).parents[2] / "tests/python"
        gated = {
            f"tests/python/{path.name}"
            for path in tests.glob("*.py")
            if "RABITQ_TEST_WHEEL" in path.read_text(encoding="utf-8")
        }
        self.assertTrue(gated)
        self.assertLessEqual(gated, WHEEL_TESTS)
        for path in WHEEL_TESTS:
            with self.subTest(path=path):
                self.assertTrue((tests.parents[1] / path).is_file())
                self.assertIn("wheels", classify([path]))

    def test_known_support_paths_do_not_select_unrelated_builds(self):
        cases = {
            ".github/ISSUE_TEMPLATE/config.yml": set(),
            ".github/ISSUE_TEMPLATE/bug_report.yml": set(),
            ".github/CODEOWNERS": set(),
            ".github/release.yml": {"python_quality"},
            ".github/workflows/pr-labels.yml": {"python_quality"},
            ".github/workflows/prune-ccache.yml": {"python_quality"},
            ".github/workflows/rerun-unassigned.yml": {"python_quality"},
            ".github/workflows/weekly.yml": {"python_quality"},
            "benchmarks/plot_results.py": {"python_quality"},
            "sample/run_cpp.sh": {"shell"},
            "sample/run_python.sh": {"shell"},
            "example.sh": {"shell"},  # Deleted paths still occur in a push diff.
            "example_py.sh": {"shell"},
            "python/ivf.py": {"python_quality", "python_build"},
            "python/utils/io.py": {"python_quality", "python_build"},
            "tests/core_consumer/run.cmake": {"cpp", "cpp_core", "python_quality"},
            "tests/fixtures/core_api_v1/consumer.cpp": {"cpp", "cpp_core"},
            ".github/scripts/repair_windows_wheel.py": {"python_quality", "wheels"},
            ".github/scripts/test_repair_windows_wheel.py": {
                "python_quality",
                "wheels",
            },
        }
        for path, expected in cases.items():
            with self.subTest(path=path):
                self.assertEqual(classify([path]), expected)

    def test_support_paths_do_not_mask_source_or_unknown_changes(self):
        support = [".github/ISSUE_TEMPLATE/config.yml", "benchmarks/plot_results.py"]
        self.assertEqual(
            classify(support + ["src/core/api.cpp"]),
            {
                "benchmarks",
                "cpp",
                "cpp_core",
                "cpp_format",
                "cpp_tidy",
                "python_build",
                "python_quality",
                "wheels",
                "consumer_isa",
            },
        )
        self.assertEqual(classify(support + ["unknown-build-input"]), set(GROUPS))
        self.assertEqual(classify(["benchmarks/new_kernel.cpp"]), set(GROUPS))

    def test_shared_code_runs_cpp_and_python(self):
        library = {
            "cpp",
            "cpp_format",
            "cpp_tidy",
            "python_build",
            "wheels",
            "benchmarks",
            "consumer_isa",
        }
        for path, core in (
            ("include/rabitqlib/index/ivf/ivf.hpp", False),
            ("src/simd/dispatch.cpp", True),
        ):
            with self.subTest(path=path):
                self.assertEqual(
                    classify([path]), library | ({"cpp_core"} if core else set())
                )

    def test_index_only_cpp_changes_skip_core_consumers(self):
        for path in (
            "src/index/ivf/ivf.cpp",
            "src/clustering/kmeans.cpp",
            "include/rabitqlib/index/hnsw/hnsw.hpp",
            "include/rabitqlib/clustering/qgkmeans.hpp",
            "include/rabitqlib/third/hnswlib/hnswalg.h",
            "tests/unit/rabitqlib/index/symqg_test.cpp",
            "tests/unit/rabitqlib/clustering/qgkmeans_test.cpp",
            "tests/failures/construction_failure_test.cpp",
            "tests/failures/hnsw_add_allocation_test.cpp",
            "tests/consumer/main.cpp",
            "tests/integration/cpp_example_index_check.cpp",
            "sample/cpp/ivf_rabitq_querying.cpp",
        ):
            with self.subTest(path=path):
                selected = classify([path])
                self.assertIn("cpp", selected)
                self.assertNotIn("cpp_core", selected)
        for path in (
            "src/core/api.cpp",
            "src/fastscan/fastscan_avx2.cpp",
            "include/rabitqlib/core/api.hpp",
            "include/rabitqlib/utils/space.hpp",
            "include/rabitqlib/third/Eigen/Core",
            "tests/unit/rabitqlib/quantization/core_api_test.cpp",
            "tests/unit/rabitqlib/utils/thread_count_test.cpp",
            "tests/common/temp_file.hpp",
            "tests/failures/compact_codes_failure_test.cpp",
            "tests/CMakeLists.txt",
            "tests/core_consumer/CMakeLists.txt",
            "sample/cpp/core/main.cpp",
            "sample/cpp/fastscan/main.cpp",
            "CMakeLists.txt",
        ):
            with self.subTest(path=path):
                self.assertLessEqual({"cpp", "cpp_core"}, classify([path]))
        self.assertIn(
            "cpp_core", classify(["src/index/ivf/ivf.cpp", "src/core/api.cpp"])
        )

    def test_language_specific_changes(self):
        cases = {
            "tests/unit/rabitqlib/index/ivf_test.cpp": {"cpp", "cpp_format"},
            "tests/dispatch/fastscan_no_simd_test.cpp": {
                "cpp",
                "cpp_core",
                "cpp_format",
            },
            "tests/allocation/core_api_no_alloc.cpp": {"cpp", "cpp_core", "cpp_format"},
            "tests/failures/construction_failure_test.cpp": {"cpp", "cpp_format"},
            "sample/cpp/ivf_rabitq_querying.cpp": {"cpp", "cpp_format"},
            "python_bindings/ivf_bindings.cpp": {
                "benchmarks",
                "cpp_format",
                "cpp_tidy",
                "python_build",
                "wheels",
            },
            "python_bindings/__init__.py": {
                "python_quality",
                "python_build",
                "wheels",
                "benchmarks",
            },
            "python_bindings/licenses/LLVM-OpenMP.txt": {
                "python_build",
                "wheels",
                "benchmarks",
            },
            "tests/python/test_cpp_clustering_examples.py": {"cpp", "python_quality"},
            "tests/python/conftest.py": {
                "cpp",
                "python_quality",
                "python_build",
                "wheels",
            },
            "tests/python/test_ivf.py": {"python_quality", "python_build"},
            "tests/python/fixtures/ivf_legacy_4bit.index": {"python_build"},
            "tests/python/test_wheel_macos.py": {
                "python_quality",
                "python_build",
                "wheels",
            },
            "tests/test_mypy.py": {"python_quality", "python_build"},
            "sample/python/ivf_rabitq_indexing.py": {
                "python_quality",
                "python_build",
            },
            "sample/python/clustering_cli/ivf.py": {
                "python_quality",
                "python_build",
            },
            "sample/python/clustering_cli/utils/io.py": {
                "python_quality",
                "python_build",
            },
            ".github/scripts/prepare_release.py": {"python_quality"},
            "scripts/check-python.sh": {"shell", "python_quality"},
            "scripts/build-macos-openmp.sh": {"shell", "wheels"},
            "scripts/check-tidy.sh": {"shell", "cpp_tidy", "python_quality"},
            "scripts/check-format.sh": {"shell", "cpp_format", "python_quality"},
            "scripts/check-includes.sh": {"shell"},
            "scripts/check-isa-symbols.sh": {"shell", "cpp", "cpp_tidy"},
            "scripts/check-consumer-isa.sh": {"shell", "consumer_isa"},
            "scripts/consumer_isa/check.py": {"consumer_isa", "python_quality"},
            "scripts/consumer_isa/probes.py": {"consumer_isa", "python_quality"},
            "scripts/consumer_isa/test_check.py": {"consumer_isa", "python_quality"},
            "scripts/consumer_isa/isa_allowlist.txt": {"consumer_isa"},
            "scripts/consumer_isa/eigen_allowlist.txt": {"consumer_isa"},
            ".clang-format": {"cpp_format"},
            ".clang-tidy": {"cpp_tidy"},
            ".github/workflows/test.yaml": {
                "cpp",
                "cpp_core",
                "cpp_format",
                "cpp_tidy",
                "python_quality",
                "shell",
                "benchmarks",
                "consumer_isa",
            },
        }
        for path, expected in cases.items():
            with self.subTest(path=path):
                self.assertEqual(classify([path]), expected)

    def test_build_configuration_selects_affected_checks(self):
        self.assertEqual(
            classify(["pyproject.toml"]),
            {"python_quality", "python_build", "wheels", "benchmarks"},
        )
        for path in ("CMakeLists.txt", "cmake/RaBitQLibConfig.cmake.in"):
            with self.subTest(path=path):
                self.assertEqual(
                    classify([path]),
                    {
                        "cpp",
                        "cpp_core",
                        "cpp_tidy",
                        "python_build",
                        "wheels",
                        "benchmarks",
                        "consumer_isa",
                    },
                )

    def test_mixed_changes_and_renamed_source(self):
        self.assertIn("cpp", classify(["docs/new.md", "src/deleted.cpp"]))
        self.assertEqual(
            classify(["sample/python/tool.py", "tests/unit/example.cpp"]),
            {
                "cpp",
                "cpp_core",
                "cpp_format",
                "python_quality",
                "python_build",
            },
        )

    def test_unknown_inputs_run_everything(self):
        for path in ("new-build.config", ".editorconfig"):
            self.assertEqual(classify([path]), set(GROUPS))

    def test_routing_edits_run_everything_only_with_code(self):
        self.assertLessEqual(SELECTION_PATHS, CI_ROUTING_PATHS)
        for path in SELECTION_PATHS:
            for companions, expected in (
                ([], {"python_quality"}),
                (["docs/maintaining.md"], {"python_quality", "docs"}),
                (["scripts/check-python.sh"], {"python_quality", "shell"}),
                # Other workflows keep their own selection.
                (
                    [".github/workflows/python.yml"],
                    {"python_quality", "python_build"},
                ),
                (
                    [".github/workflows/test.yaml"],
                    classify([".github/workflows/test.yaml"]),
                ),
                (["src/core/api.cpp"], set(GROUPS)),
                (["tests/python/test_ivf.py"], set(GROUPS)),
                ([".github/workflows/python.yml", "CMakeLists.txt"], set(GROUPS)),
                (["unknown-build-input"], set(GROUPS)),
            ):
                for order in ([path, *companions], [*companions, path]):
                    with self.subTest(order=order):
                        self.assertEqual(classify(order), expected)

    def test_pr_uses_complete_base_diff(self):
        with patch(
            "ci_changes.git", side_effect=["merge-base", "README.md\0src/changed.cpp\0"]
        ) as git:
            result = detect(
                "pull_request", {"pull_request": {"base": {"sha": "base"}}}, "42/merge"
            )
        self.assertIn("cpp", result)
        self.assertEqual(git.call_args_list[0].args, ("merge-base", "base", "HEAD"))
        self.assertEqual(
            git.call_args_list[1].args,
            ("diff", "--name-only", "--no-renames", "-z", "merge-base", "HEAD"),
        )

    def test_push_compares_whole_pushed_range(self):
        with patch("ci_changes.git", return_value="tests/python/test_ivf.py\0") as git:
            result = detect("push", {"before": "old-tip"}, "master")
        self.assertIn("python_build", result)
        git.assert_called_once_with(
            "diff", "--name-only", "--no-renames", "-z", "old-tip", "HEAD"
        )

    def test_unreleased_version_forces_full_ci_even_for_docs(self):
        for tags, expected in (("", set(GROUPS)), ("v0.3.3", set())):
            with (
                patch("ci_changes.git", side_effect=["README.md\0", tags]),
                patch(
                    "ci_changes.Path.read_text",
                    return_value='[project]\nversion = "0.3.3"',
                ),
            ):
                self.assertEqual(detect("push", {"before": "base"}, "main"), expected)

    def test_ci_routing_changes_run_workflow_checks_on_prs_but_not_on_tagged_main(self):
        paths = [
            ".github/scripts/ci_changes.py",
            ".github/scripts/test_ci_changes.py",
            ".github/workflows/changes.yml",
            ".github/workflows/test.yaml",
            "docs/maintaining.md",
        ]
        changed = "\0".join(paths) + "\0"
        with patch("ci_changes.git", side_effect=["merge-base", changed]):
            self.assertEqual(
                detect(
                    "pull_request",
                    {"pull_request": {"base": {"sha": "base"}}},
                    "42/merge",
                ),
                classify([".github/workflows/test.yaml"]) | {"docs"},
            )
        for changed_paths, tags, expected in (
            (paths, "v0.3.3", {"python_quality", "docs"}),
            (paths, "", set(GROUPS)),
            (paths + ["src/simd/dispatch.cpp"], "v0.3.3", set(GROUPS)),
        ):
            with self.subTest(changed_paths=changed_paths, tags=tags):
                with (
                    patch(
                        "ci_changes.git",
                        side_effect=["\0".join(changed_paths) + "\0", tags],
                    ),
                    patch(
                        "ci_changes.Path.read_text",
                        return_value='[project]\nversion = "0.3.3"',
                    ),
                ):
                    self.assertEqual(
                        detect("push", {"before": "base"}, "main"), expected
                    )

    def test_tagged_main_routing_changes_preserve_lightweight_companion_checks(self):
        # Complete changed-file set from PR #148, including its lint helper.
        routing = [
            ".github/scripts/ci_changes.py",
            ".github/scripts/test_ci_changes.py",
            ".github/workflows/test.yaml",
            "docs/development.md",
            "docs/maintaining.md",
        ]
        for companions, expected in (
            (["scripts/check-python.sh"], {"python_quality", "shell"}),
            (["sample/run_cpp.sh"], {"python_quality", "shell"}),
            (["benchmarks/build_indexes.py"], {"python_quality"}),
            ([".github/ISSUE_TEMPLATE/config.yml"], {"python_quality"}),
            (["src/core/api.cpp"], set(GROUPS)),
            (["python_bindings/__init__.py"], set(GROUPS)),
            (["scripts/build-macos-openmp.sh"], set(GROUPS)),
            (["scripts/check-tidy.sh"], set(GROUPS)),
            (["benchmarks/core/main.cpp"], set(GROUPS)),
            (["CMakeLists.txt"], set(GROUPS)),
            (["pyproject.toml"], set(GROUPS)),
            (["unknown-build-input"], set(GROUPS)),
            (["scripts/check-python.sh", "src/core/api.cpp"], set(GROUPS)),
            (["python/ivf.py", "sample/python/clustering_cli/ivf.py"], set(GROUPS)),
        ):
            changed = "\0".join(routing + companions) + "\0"
            workflow = classify([".github/workflows/test.yaml"]) | {"docs"}
            for event, ref, tags, result in (
                ("push", "main", "v0.7.0", expected | {"docs"}),
                ("push", "main", "", set(GROUPS)),
                ("push", "master", None, expected | workflow),
                ("pull_request", "148/merge", None, expected | workflow),
            ):
                replies = (
                    ["merge-base", changed] if event == "pull_request" else [changed]
                )
                if tags is not None:
                    replies.append(tags)
                payload = (
                    {"pull_request": {"base": {"sha": "base"}}}
                    if event == "pull_request"
                    else {"before": "base"}
                )
                with self.subTest(
                    companions=companions, event=event, ref=ref, tags=tags
                ):
                    with (
                        patch("ci_changes.git", side_effect=replies),
                        patch(
                            "ci_changes.Path.read_text",
                            return_value='[project]\nversion = "0.7.0"',
                        ),
                    ):
                        self.assertEqual(detect(event, payload, ref), result)

    def test_release_events_and_new_branches_run_everything(self):
        for event, payload, ref in (
            ("workflow_dispatch", {}, "main"),
            ("schedule", {}, "main"),
            ("workflow_run", {}, "main"),
            ("push", {"before": "0" * 40}, "main"),
        ):
            self.assertEqual(detect(event, payload, ref), set(GROUPS))

    def test_diff_failure_is_not_treated_as_docs_only(self):
        with patch(
            "ci_changes.git", side_effect=subprocess.CalledProcessError(1, "git")
        ):
            with self.assertRaises(subprocess.CalledProcessError):
                detect("push", {"before": "missing"}, "main")


if __name__ == "__main__":
    unittest.main()
