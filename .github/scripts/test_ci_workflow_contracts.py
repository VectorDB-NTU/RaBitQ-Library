"""Check lightweight CI coverage and workflow scheduling contracts."""

import fnmatch
import json
import os
import re
import subprocess
import sys
import tempfile
import tomllib
import unittest
from pathlib import Path

import yaml
from ci_changes import GROUPS, classify
from workflow_data import (
    ROOT,
    WORKFLOWS,
    job,
    load_workflow,
    needs,
    runs,
    step,
    steps,
    uses,
)


class WorkflowContractsTest(unittest.TestCase):
    def test_ctest_invocations_reject_empty_selections(self):
        commands = [
            command
            for filename in ("test.yaml", "weekly.yml")
            for job_data in load_workflow(filename)["jobs"].values()
            for run in runs(job_data)
            for command in re.findall(r"\bctest\s+[^\n]+", run)
        ]
        self.assertTrue(commands)
        for command in commands:
            with self.subTest(command=command):
                self.assertEqual(
                    re.findall(r"--no-tests(?:=|\s+)(\w+)", command), ["error"]
                )

        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run(
                ["ctest", "--test-dir", directory, "--no-tests=error"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("No tests were found", result.stdout + result.stderr)

    def test_every_selected_group_reaches_the_jobs(self):
        # A missing output is an empty string: a job that tests for 'true' would be
        # skipped, and a skipped required check passes.
        changes = load_workflow("changes.yml")
        detect = job(changes, "detect")
        self.assertEqual(
            detect["outputs"],
            {group: f"${{{{ steps.paths.outputs.{group} }}}}" for group in GROUPS},
        )
        self.assertEqual(
            changes["on"]["workflow_call"]["outputs"],
            {
                group: {"value": f"${{{{ jobs.detect.outputs.{group} }}}}"}
                for group in GROUPS
            },
        )
        (select,) = [entry for entry in steps(detect) if entry.get("id") == "paths"]
        self.assertEqual(select["run"], "python3 .github/scripts/ci_changes.py")
        used = set()
        for path in sorted((ROOT / ".github/workflows").glob("*.y*ml")):
            for name, job_data in load_workflow(path.name).get("jobs", {}).items():
                groups = set(
                    re.findall(
                        r"needs\.changes\.outputs\.(\w+)",
                        json.dumps(job_data, ensure_ascii=False),
                    )
                )
                if groups:
                    with self.subTest(workflow=path.name, job=name):
                        self.assertLessEqual(groups, set(GROUPS))
                        self.assertIn("changes", needs(job_data))
                used |= groups
        self.assertEqual(used, set(GROUPS))

    def test_one_full_build_per_compiler_owns_the_compile_failures(self):
        workflow = load_workflow("test.yaml")
        owners = set()
        for name, job_data in workflow["jobs"].items():
            for run in runs(job_data):
                # Test trees of the library itself; consumers have no such tests.
                for command in re.findall(
                    r"ctest --test-dir build(?:-clang|-windows|-sanitizers|-install)? "
                    r"[^\n]*(?:\n +-[^\n]*)*",
                    run.replace("\\\n", "\n"),
                ):
                    if "-LE compile-failure" not in command:
                        owners.add(name)
        # GCC, Clang, MSVC and AppleClang.
        self.assertEqual(
            owners, {"downstream-consumer", "clang", "windows", "macos-arm64"}
        )
        consumers = (ROOT / "tests/core_consumer/run.cmake").read_text()
        self.assertIn("-LE compile-failure", consumers)

    def test_compile_failure_output_is_attributed_to_its_target(self):
        ninja = (
            "[1/2] Building CXX object tests/CMakeFiles/reject_a.dir/x.cpp.o\n"
            "FAILED: [code=1] tests/CMakeFiles/reject_a.dir/x.cpp.o\n"
            "g++ -o tests/CMakeFiles/reject_a.dir/x.cpp.o\n"
            "x.hpp:1:2: error: static assertion failed: message a; with [T = int]\n"
            "[2/2] Building CXX object tests/CMakeFiles/reject_ab.dir/x.cpp.o\n"
            "x.hpp:1:2: error: static assertion failed: message b\n"
            "ninja: build stopped: cannot make progress due to previous errors.\n"
        )
        msbuild = (
            "  x.cpp\n"
            r"C:\x.hpp(1,2): error C2338: static_assert failed: 'message b' "
            "[C:\\b\\tests\\reject_ab.vcxproj]\n"
            r"C:\x.hpp(1,2): error C2338: static_assert failed: 'message a' "
            "[C:\\b\\tests\\reject_a.vcxproj]\n"
        )
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "log"
            for text in (ninja, msbuild):
                log.write_text(text)
                for target, own, other in (
                    ("reject_a", "message a", "message b"),
                    ("reject_ab", "message b", "message a"),
                    ("reject", None, "message a"),
                ):
                    with self.subTest(target=target, msbuild=text is msbuild):
                        result = subprocess.run(
                            [
                                "cmake",
                                f"-DLOG={log}",
                                f"-DTARGET={target}",
                                "-P",
                                str(
                                    ROOT / "tests/core_consumer/compile_failures.cmake"
                                ),
                            ],
                            capture_output=True,
                            text=True,
                            check=False,
                        )
                        output = result.stdout + result.stderr
                        self.assertEqual(result.returncode == 0, own is not None)
                        self.assertNotIn(other, output)
                        if own:
                            self.assertIn(own, output)

    def test_wheels_preserve_abi_coverage_and_release_gates(self):
        workflow = load_workflow("release.yml")
        config = tomllib.loads((ROOT / "pyproject.toml").read_text())
        wheels = config["tool"]["cibuildwheel"]
        # Keep the full installed-wheel suite and platform repair hooks.
        self.assertIn("pytest {project}/tests/python", wheels["test-command"])
        self.assertIn("delocate-wheel", wheels["macos"]["repair-wheel-command"])
        self.assertIn(
            ".github/scripts/repair_windows_wheel.py",
            wheels["windows"]["repair-wheel-command"],
        )
        self.assertIn("scripts/build-macos-openmp.sh", wheels["macos"]["before-all"])
        # Wheels are top-level builds, where native tuning defaults to ON. A platform
        # environment table replaces the global one, so each must repeat the OFF.
        environments = [wheels["environment"]] + [
            wheels[platform]["environment"]
            for platform in ("linux", "macos", "windows")
            if "environment" in wheels.get(platform, {})
        ]
        for environment in environments:
            self.assertIn(
                "-DRABITQ_ENABLE_NATIVE_OPTIMIZATION=OFF", environment["CMAKE_ARGS"]
            )
        patterns = [
            entry["with"]["pattern"]
            for job_data in workflow["jobs"].values()
            for entry in uses(job_data, "actions/download-artifact")
        ]
        self.assertEqual(patterns, ["*-wheels*", "*-wheels*"])
        pr_selection = (
            r"github\.event_name == 'pull_request' && '([^']+)' \|\| '([^']+)'"
        )

        def selections(build, event):
            """Return the cibuildwheel identifier patterns and artifact names."""
            cibw = next(
                entry
                for entry in steps(build)
                if "pypa/cibuildwheel" in entry.get("uses", "")
            )["env"]["CIBW_BUILD"]
            artifact = uses(build, "actions/upload-artifact")[0]["with"]["name"]
            matrix = build.get("strategy", {}).get("matrix")
            if matrix is None:
                pr, release = re.search(pr_selection, cibw).groups()
                return [(pr if event == "pull_request" else release, artifact)]
            # One runner per ABI: the matrix itself carries the event-specific list.
            self.assertFalse(build["strategy"]["fail-fast"])
            pr, release = re.search(pr_selection, matrix["abi"]).groups()
            values = json.loads(pr if event == "pull_request" else release)
            return [
                (
                    cibw.replace("${{ matrix.abi }}", abi),
                    artifact.replace("${{ matrix.abi }}", abi),
                )
                for abi in values
            ]

        artifacts = set()
        verdicts = set()
        for prefix, tag, check_name, pr_abis in (
            ("linux", "manylinux_x86_64", "Linux x86-64 wheels", (311, 315)),
            ("linux-arm64", "manylinux_aarch64", "Linux ARM64 wheels", (311, 315)),
            ("windows", "win_amd64", "Windows x86-64 wheels", (311, 315)),
            # macOS runners are scarce, so pull requests build one ABI there.
            ("macos", "macosx_arm64", "macOS arm64 wheels", (315,)),
        ):
            with self.subTest(platform=prefix):
                build = job(workflow, f"{prefix}-wheel-build")
                supported = {
                    identifier
                    for identifier in wheels["build"].split()
                    if identifier.endswith(f"-{tag}")
                }
                for event, abis in (
                    ("pull_request", pr_abis),
                    ("push", (311, 312, 313, 314, 315)),
                    ("schedule", (311, 312, 313, 314, 315)),
                ):
                    selected = set()
                    for patterns_text, artifact in selections(build, event):
                        selected |= {
                            identifier
                            for identifier in supported
                            if any(
                                fnmatch.fnmatchcase(identifier, pattern)
                                for pattern in patterns_text.split()
                            )
                        }
                        self.assertTrue(fnmatch.fnmatchcase(artifact, "*-wheels*"))
                        if event == "push":
                            self.assertNotIn(artifact, artifacts)
                            artifacts.add(artifact)
                    self.assertEqual(selected, {f"cp{abi}-{tag}" for abi in abis})
                self.assertNotIn("continue-on-error", build)
                for entry in steps(build):
                    self.assertNotIn("CIBW_TEST", " ".join(entry.get("env", {})))
                    self.assertNotIn("continue-on-error", entry)
                gate = job(workflow, f"{prefix}-wheels")
                self.assertEqual(gate["name"], check_name)
                # The gate always runs so that a build skipped because the
                # eligibility check failed cannot satisfy the required check.
                self.assertEqual(
                    needs(gate), ["prepare", "changes", f"{prefix}-wheel-build"]
                )
                self.assertEqual(gate["if"], "${{ always() }}")
                (verdict_step,) = steps(gate)
                self.assertEqual(
                    verdict_step["env"],
                    {
                        "PREPARE_RESULT": "${{ needs.prepare.result }}",
                        "BUILD_SELECTED": "${{ needs.prepare.outputs.build }}",
                        "CHANGES_RESULT": "${{ needs.changes.result }}",
                        "WHEELS_SELECTED": "${{ needs.changes.outputs.wheels }}",
                        "BUILD_RESULT": f"${{{{ needs.{prefix}-wheel-build.result }}}}",
                    },
                )
                verdicts.add(verdict_step["run"])
        # One shared verdict script, exercised over every input combination.
        (command,) = verdicts
        results = ("success", "failure", "cancelled", "skipped", "")
        for prepare in results:
            for selected in ("true", "false", ""):
                for changes in results:
                    for wheels in ("true", "false", ""):
                        for build in results:
                            if build == "success":
                                expected = True
                            elif build != "skipped":
                                expected = False
                            elif prepare == "skipped":
                                expected = True  # excluded by the workflow_run filter
                            else:
                                expected = prepare == "success" and (
                                    selected == "false"
                                    or (changes == "success" and wheels == "false")
                                )
                            with self.subTest(
                                prepare=prepare,
                                selected=selected,
                                changes=changes,
                                wheels=wheels,
                                build=build,
                            ):
                                verdict = subprocess.run(
                                    ["bash", "-e", "-c", command],
                                    env=dict(
                                        os.environ,
                                        PREPARE_RESULT=prepare,
                                        BUILD_SELECTED=selected,
                                        CHANGES_RESULT=changes,
                                        WHEELS_SELECTED=wheels,
                                        BUILD_RESULT=build,
                                    ),
                                    capture_output=True,
                                    check=False,
                                )
                                self.assertEqual(verdict.returncode == 0, expected)

    def test_weekly_wheels_build_everything_and_never_publish(self):
        workflow = load_workflow("release.yml")
        self.assertEqual(len(workflow["on"]["schedule"]), 1)
        self.assertIn(
            "(github.event_name == 'schedule' || "
            "github.event_name == 'workflow_dispatch') && "
            "format('{0}-{1}', github.event_name, github.sha) ||",
            workflow["concurrency"]["group"],
        )
        from test_prepare_release import ReleaseTest

        release = ReleaseTest().run_prepare(event_name="schedule")
        self.assertEqual((release["build"], release["publish"]), ("true", "false"))

    def test_tag_pushes_start_no_workflow(self):
        for path in sorted(WORKFLOWS.glob("*.y*ml")):
            triggers = load_workflow(path.name)["on"]
            with self.subTest(workflow=path.name):
                self.assertNotIn("create", triggers)
                self.assertNotIn("release", triggers)
                if "push" in triggers:
                    # Without a branch filter, a push trigger also matches tags.
                    self.assertEqual(list(triggers["push"]), ["branches"])

    def test_publishing_requires_the_eligibility_check(self):
        self.assertEqual(
            set(load_workflow("release.yml")["on"]),
            {"pull_request", "workflow_dispatch", "schedule", "workflow_run"},
        )
        writers = set()
        for path in sorted(WORKFLOWS.glob("*.y*ml")):
            workflow = load_workflow(path.name)
            # Jobs without their own permissions inherit these.
            defaults = workflow.get("permissions", "write-all")
            for name, data in workflow["jobs"].items():
                granted = data.get("permissions", defaults)
                if (
                    granted == "write-all"
                    or "environment" in data
                    or "write" in (granted.get("contents"), granted.get("id-token"))
                ):
                    writers.add((path.name, name))
        release_jobs = {"release-tag", "pypi-publish", "github-release"}
        self.assertEqual(
            writers,
            {("release.yml", name) for name in release_jobs} | {("docs.yml", "deploy")},
        )
        workflow = load_workflow("release.yml")
        for name in sorted(release_jobs):
            with self.subTest(job=name):
                data = job(workflow, name)
                self.assertIn("prepare", needs(data))
                self.assertEqual(
                    " ".join(data["if"].split()),
                    "github.event_name == 'workflow_run' && "
                    "needs.prepare.outputs.publish == 'true'",
                )
        prepare = job(workflow, "prepare")
        self.assertEqual(
            prepare["outputs"]["publish"], "${{ steps.release.outputs.publish }}"
        )
        check = step(prepare, "Determine release version and check CI")
        self.assertEqual(check["id"], "release")
        self.assertEqual(check["run"], "python .github/scripts/prepare_release.py")
        # Runs for one commit share a group; runs for different commits do not.
        self.assertTrue(
            workflow["concurrency"]["group"].endswith(
                "|| github.event.pull_request.number "
                "|| github.event.workflow_run.head_sha }}"
            )
        )

    def test_published_macos_wheels_never_use_a_cached_openmp(self):
        workflow = load_workflow("release.yml")
        build = job(workflow, "macos-wheel-build")
        (restore,) = uses(build, "actions/cache/restore")
        (save,) = uses(build, "actions/cache/save")
        # Only pull requests restore, and pull requests cannot publish: see
        # test_publishing_requires_the_eligibility_check.
        self.assertEqual(restore["if"], "github.event_name == 'pull_request'")
        self.assertEqual(restore["with"], save["with"])
        self.assertNotIn("restore-keys", restore["with"])
        # The weekly run saves the copy that every pull request can restore.
        self.assertEqual(
            step(build, "Identify the OpenMP build")["if"],
            "github.event_name == 'pull_request' || github.event_name == 'schedule'",
        )
        config = tomllib.loads((ROOT / "pyproject.toml").read_text())
        prefix = config["tool"]["cibuildwheel"]["macos"]["environment"][
            "RABITQ_OPENMP_PREFIX"
        ]
        self.assertEqual(prefix, f"$(pwd)/{restore['with']['path']}")
        with tempfile.TemporaryDirectory() as directory:
            library = Path(directory) / "lib/libomp.dylib"
            library.parent.mkdir()
            library.touch()
            subprocess.run(
                ["bash", str(ROOT / "scripts/build-macos-openmp.sh"), directory],
                env=dict(
                    os.environ, MACOSX_DEPLOYMENT_TARGET="14.0", PATH="/usr/bin:/bin"
                ),
                check=True,
                capture_output=True,
            )

    def test_installed_typing_checks_are_required(self):
        config = tomllib.loads((ROOT / "pyproject.toml").read_text())
        test_dependencies = config["project"]["optional-dependencies"]["test"]
        wheel_dependencies = config["tool"]["cibuildwheel"]["test-requires"]
        checker = [value for value in test_dependencies if value.startswith("mypy==")]
        self.assertEqual(len(checker), 1)
        self.assertFalse(any(value.startswith("mypy") for value in wheel_dependencies))
        wheels = config["tool"]["cibuildwheel"]
        typing_overrides = [
            o for o in wheels["overrides"] if checker[0] in o.get("test-requires", [])
        ]
        self.assertEqual(len(typing_overrides), 1)
        override = typing_overrides[0]
        self.assertEqual(override["inherit"]["test-requires"], "append")
        self.assertEqual(override["inherit"]["test-command"], "append")
        self.assertIn("pytest {project}/tests/test_mypy.py", override["test-command"])
        self.assertEqual(
            {
                identifier
                for identifier in wheels["build"].split()
                if fnmatch.fnmatchcase(identifier, override["select"])
            },
            {f"cp{abi}-manylinux_x86_64" for abi in (311, 312, 313, 314, 315)},
        )
        self.assertIn(
            "--ignore={project}/tests/python/test_benchmark_protocol.py",
            wheels["test-command"],
        )
        self.assertFalse(
            any(value.startswith("mypy") for value in config["project"]["dependencies"])
        )
        build = job(load_workflow("python.yml"), "python-build")
        commands = runs(build)
        self.assertTrue(any('pip install ".[test,typing]"' in run for run in commands))
        self.assertNotIn("continue-on-error", build)
        self.assertIn(
            "pytest {project}/tests/python",
            config["tool"]["cibuildwheel"]["test-command"],
        )
        self.assertNotIn(
            "--ignore={project}/tests/python/test_editor_support.py",
            config["tool"]["cibuildwheel"]["test-command"],
        )
        self.assertLessEqual(
            {"python_build", "python_quality", "wheels"},
            classify(["python_bindings/__init__.pyi"]),
        )
        for path in ("tests/python/typing/public_api.py", "tests/test_mypy.py"):
            with self.subTest(path=path):
                self.assertEqual({"python_build", "python_quality"}, classify([path]))

    def test_source_installs_run_the_wheel_suite_and_typing_checks(self):
        # Python-only changes and nonrelease pushes build no wheels, so the source
        # installs must run the same suite, on every event.
        from test_prepare_release import ReleaseTest

        release = ReleaseTest().run_prepare(tags="v0.3.3", tag_sha="b" * 40)
        self.assertEqual(release["build"], "false")
        config = tomllib.loads((ROOT / "pyproject.toml").read_text())
        wheel_suite = config["tool"]["cibuildwheel"]["test-command"]
        expected = sorted(wheel_suite.replace("{project}/", "").split())
        workflow = load_workflow("python.yml")
        for name in ("python-build", "python-windows"):
            with self.subTest(job=name):
                suite = step(job(workflow, name), "Test source installation")
                self.assertNotIn("if", suite)
                self.assertEqual(suite["env"], {"OMP_NUM_THREADS": "2"})
                command = suite["run"].removeprefix("python -m ").strip()
                self.assertEqual(sorted(command.split()), expected)
        typing = step(job(workflow, "python-build"), "Check installed Python types")
        self.assertNotIn("if", typing)
        self.assertIn("pytest tests/test_mypy.py", typing["run"])
        for path in (
            "tests/test_mypy.py",
            "tests/python/test_editor_support.py",
            "python_bindings/__init__.pyi",
        ):
            with self.subTest(path=path):
                self.assertIn("python_build", classify([path]))

    def test_pyright_checks_are_required_and_scoped(self):
        config = tomllib.loads((ROOT / "pyproject.toml").read_text())
        self.assertEqual(
            set(config["tool"]["pyright"]["include"]),
            {
                "tests/python/typing/public_api.py",
                "tests/python/test_editor_support.py",
                "tests/test_pyright.py",
            },
        )
        self.assertEqual(config["tool"]["pyright"]["typeCheckingMode"], "standard")
        self.assertTrue(
            any(
                dependency.startswith("pyright==")
                for dependency in config["project"]["optional-dependencies"]["typing"]
            )
        )
        self.assertFalse(
            any(
                dependency.startswith("pyright")
                for dependency in config["project"]["dependencies"]
            )
        )
        self.assertFalse(
            any(
                dependency.startswith("pyright")
                for dependency in config["tool"]["cibuildwheel"]["test-requires"]
            )
        )
        build = job(load_workflow("python.yml"), "python-build")
        (node,) = uses(build, "actions/setup-node")
        self.assertEqual(node["uses"], "actions/setup-node@v7")
        self.assertEqual(node["with"]["node-version"], "24")
        commands = runs(build)
        self.assertTrue(any('pip install ".[test,typing]"' in run for run in commands))
        self.assertTrue(
            any("python -m pytest tests/test_pyright.py" in run for run in commands)
        )
        self.assertNotIn("continue-on-error", build)
        self.assertEqual(
            classify(["tests/test_pyright.py"]), {"python_quality", "python_build"}
        )

    def test_tidy_rejects_empty_scope_and_propagates_analysis_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            compiler = work / "compiler"
            compiler.write_text(
                "#!/usr/bin/env bash\n"
                "printf '%s\\n' '#include <...> search starts here:' "
                "' /test/include' 'End of search list.'\n"
            )
            compiler.chmod(0o755)
            runner = work / "runner"
            marker = work / "analyzed"
            runner.write_text(
                f"#!{sys.executable}\n"
                "import os, sys\n"
                "from pathlib import Path\n"
                "Path(os.environ['TIDY_MARKER']).touch()\n"
                "sys.exit(int(os.environ['ANALYSIS_STATUS']))\n"
            )
            runner.chmod(0o755)
            for entries, status, selected in (
                ([], 0, False),
                ([{"directory": str(work), "file": "foreign.cpp"}], 0, False),
                ([{"directory": str(ROOT), "file": "src/core/api.cpp"}], 0, True),
                ([{"directory": str(ROOT / "src"), "file": "core/api.cpp"}], 0, True),
                ([{"directory": str(ROOT), "file": "src/core/api.cpp"}], 7, True),
            ):
                with self.subTest(entries=entries, status=status):
                    (work / "compile_commands.json").write_text(json.dumps(entries))
                    marker.unlink(missing_ok=True)
                    result = subprocess.run(
                        ["bash", str(ROOT / "scripts/check-tidy.sh"), str(work)],
                        env=dict(
                            os.environ,
                            CXX=str(compiler),
                            RUN_CLANG_TIDY=str(runner),
                            PYTHON=sys.executable,
                            TIDY_MARKER=str(marker),
                            ANALYSIS_STATUS=str(status),
                        ),
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    self.assertEqual(result.returncode == 0, selected and status == 0)
                    self.assertEqual(marker.exists(), selected)
                    if not selected:
                        self.assertIn(
                            "no matching first-party translation units", result.stderr
                        )
                    if result.returncode:
                        self.assertNotIn("clang-tidy passed", result.stdout)

    def test_format_checker_propagates_file_list_failures(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "scripts").mkdir()
            (root / "bin").mkdir()
            git = root / "bin/git"
            git.write_text(f"#!{sys.executable}\nprint({str(root)!r})\n")
            git.chmod(0o755)
            formatter = root / "bin/formatter"
            log = root / "formatted.json"
            formatter.write_text(
                f"#!{sys.executable}\n"
                "import json, os, sys\n"
                "from pathlib import Path\n"
                "if sys.argv[1:] == ['--version']:\n"
                "    print('clang-format version 23.1.4')\n"
                "else:\n"
                "    Path(os.environ['FORMAT_LOG']).write_text(json.dumps(sys.argv[1:]))\n"
                "    sys.exit(int(os.environ.get('FORMAT_STATUS', '0')))\n"
            )
            formatter.chmod(0o755)
            env = dict(
                os.environ,
                PATH=str(root / "bin") + os.pathsep + os.environ["PATH"],
                CLANG_FORMAT=str(formatter),
                FORMAT_LOG=str(log),
            )
            helper = root / "scripts/clang-format-files.sh"
            filename = str(root / "space and\nnewline.cpp")
            for mode, content, status, expected in (
                ("missing", None, "0", False),
                ("failed", "sys.exit(7)\n", "0", False),
                (
                    "partial",
                    f"sys.stdout.write({filename!r} + '\\0')\nsys.exit(7)\n",
                    "0",
                    False,
                ),
                ("empty", "sys.exit(0)\n", "0", True),
                ("valid", f"sys.stdout.write({filename!r} + '\\0')\n", "0", True),
                (
                    "format-error",
                    f"sys.stdout.write({filename!r} + '\\0')\n",
                    "1",
                    False,
                ),
            ):
                with self.subTest(mode=mode):
                    if content is not None:
                        helper.write_text(f"#!{sys.executable}\nimport sys\n" + content)
                        helper.chmod(0o755)
                    log.unlink(missing_ok=True)
                    result = subprocess.run(
                        ["bash", str(ROOT / "scripts/check-format.sh")],
                        env=dict(env, FORMAT_STATUS=status),
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    self.assertEqual(result.returncode == 0, expected, result.stderr)
                    if mode in ("valid", "format-error"):
                        self.assertEqual(
                            json.loads(log.read_text()),
                            ["--dry-run", "--Werror", filename],
                        )
                    else:
                        self.assertFalse(log.exists())

    def test_benchmark_support_changes_keep_protocol_coverage_without_builds(self):
        for path in sorted((ROOT / "benchmarks").glob("*.py")):
            with self.subTest(path=path.name):
                self.assertEqual(
                    classify([str(path.relative_to(ROOT))]), {"python_quality"}
                )
        self.assertEqual(
            classify(["tests/python/test_benchmark_protocol.py"]), {"python_quality"}
        )
        self.assertEqual(classify(["benchmarks/unknown.py"]), set(GROUPS))
        self.assertIn(
            "cpp",
            classify(["benchmarks/build_indexes.py", "src/core/api.cpp"]),
        )
        commands = "\n".join(runs(job(load_workflow("python.yml"), "python-quality")))
        self.assertIn("tests/python/test_benchmark_protocol.py", commands)
        self.assertIn("numpy", commands)
        self.assertIn("pytest", commands)
        self.assertNotIn("pip install .", commands)

    def test_python_checker_covers_every_benchmark_python_file(self):
        with tempfile.TemporaryDirectory() as directory:
            helper = Path(directory) / "ruff"
            log = Path(directory) / "calls.jsonl"
            helper.write_text(
                f"#!{sys.executable}\n"
                "import json, os, sys\n"
                "if sys.argv[1:] == ['--version']:\n"
                "    print('ruff 0.16.1')\n"
                "else:\n"
                "    with open(os.environ['RUFF_AUDIT_LOG'], 'a') as stream:\n"
                "        stream.write(json.dumps(sys.argv[1:]) + '\\n')\n"
            )
            helper.chmod(0o755)
            subprocess.run(
                ["bash", str(ROOT / "scripts/check-python.sh")],
                env=dict(os.environ, RUFF=str(helper), RUFF_AUDIT_LOG=str(log)),
                check=True,
                capture_output=True,
                text=True,
            )
            calls = [json.loads(line) for line in log.read_text().splitlines()]
        self.assertEqual(len(calls), 2)
        for call in calls:
            covered = set()
            for argument in call:
                path = ROOT / argument
                if path.is_dir():
                    covered.update(path.rglob("*.py"))
                elif path.suffix == ".py":
                    covered.add(path)
            self.assertLessEqual(set((ROOT / "benchmarks").rglob("*.py")), covered)

    def test_concurrency_groups_distinguish_forks_and_reuse_one_pr(self):
        def group(template, number, sha, workflow):
            context = {
                "github.event.pull_request.number": number,
                "github.head_ref": "main",
                "github.sha": sha,
                "github.workflow": workflow,
            }

            def expand(match):
                return str(
                    next(
                        context[key.strip()]
                        for key in match.group(1).split("||")
                        if context[key.strip()]
                    )
                )

            return re.sub(r"\$\{\{(.*?)\}\}", expand, template)

        for filename in ("test.yaml", "python.yml"):
            template = load_workflow(filename)["concurrency"]["group"]
            with self.subTest(workflow=filename):
                self.assertNotEqual(
                    group(template, 201, "a", filename),
                    group(template, 202, "b", filename),
                )
                self.assertEqual(
                    group(template, 201, "a", filename),
                    group(template, 201, "b", filename),
                )
                self.assertNotEqual(
                    group(template, 0, "a", filename),
                    group(template, 0, "b", filename),
                )

    def test_consumers_cover_each_platform_component_and_openmp_mode(self):
        workflow = load_workflow("test.yaml")
        consumers = job(workflow, "core-consumer")
        legs = consumers["strategy"]["matrix"]["include"]
        self.assertEqual(set(consumers["strategy"]["matrix"]), {"include"})
        # One GCC and one MSVC partition own the source integrations.
        self.assertEqual(
            [(leg["os"], leg.get("openmp"), leg["integrations"]) for leg in legs],
            [
                ("ubuntu-latest", None, "ALL"),
                ("ubuntu-24.04-arm", None, "PACKAGE"),
                ("windows-2025-vs2026", "ON", "ALL"),
                ("windows-2025-vs2026", "OFF", "PACKAGE"),
            ],
        )

        def options(name, platform):
            entry = step(consumers, f"Test external core-only integrations ({name})")
            # A failed step must not hide the result of the next one.
            self.assertEqual(
                entry["if"], f"${{{{ !cancelled() && runner.os == '{platform}' }}}}"
            )
            self.assertIn("-P tests/core_consumer/run.cmake", entry["run"])
            return dict(re.findall(r"-D(\w+)=(\$\{\{.*?\}\}|\S+)", entry["run"]))

        for openmp, reference in (("ON", "OFF"), ("OFF", "ON")):
            with self.subTest(platform="Linux", openmp=openmp):
                linux = options(f"Linux, OpenMP {openmp}", "Linux")
                self.assertNotIn("RABITQ_COMPONENT", linux)
                self.assertEqual(linux["RABITQ_USE_OPENMP"], openmp)
                self.assertEqual(linux["RABITQ_RUN_REFERENCE_TESTS"], reference)
                self.assertEqual(
                    linux["RABITQ_INTEGRATIONS"], "${{ matrix.integrations }}"
                )
        for component, reference, integrations in (
            ("core", "OFF", "${{ matrix.integrations }}"),
            (
                "fastscan",
                "${{ matrix.openmp == 'OFF' && 'ON' || 'OFF' }}",
                "PACKAGE",
            ),
        ):
            with self.subTest(platform="Windows", component=component):
                windows = options(f"Windows, {component}", "Windows")
                self.assertEqual(windows["RABITQ_COMPONENT"], component)
                self.assertEqual(windows["RABITQ_USE_OPENMP"], "${{ matrix.openmp }}")
                self.assertEqual(windows["RABITQ_RUN_REFERENCE_TESTS"], reference)
                self.assertEqual(windows["RABITQ_INTEGRATIONS"], integrations)
        clang = step(job(workflow, "clang"), "Test core and FastScan integrations")
        self.assertIn("-DRABITQ_INTEGRATIONS=PACKAGE", clang["run"])

    def test_windows_source_install_runs_unless_wheel_jobs_do(self):
        source = " ".join(
            job(load_workflow("python.yml"), "python-windows")["if"].split()
        )
        self.assertEqual(
            source,
            "!cancelled() && (needs.changes.result != 'success' || "
            "(needs.changes.outputs.python_build == 'true' && "
            "(github.event_name != 'pull_request' || "
            "needs.changes.outputs.wheels != 'true')))",
        )
        # A pull request that skips it must start the wheel workflow.
        triggers = {
            filename: load_workflow(filename)["on"]["pull_request"]
            for filename in ("python.yml", "release.yml")
        }
        self.assertEqual(triggers["python.yml"], triggers["release.yml"])

    def test_one_macos_job_owns_every_cpp_check(self):
        workflow = load_workflow("test.yaml")
        self.assertEqual(
            [
                name
                for name, data in workflow["jobs"].items()
                if "macos" in json.dumps([data.get("runs-on"), data.get("strategy")])
            ],
            ["macos-arm64"],
        )
        macos = job(workflow, "macos-arm64")
        self.assertEqual(macos["name"], "Native Apple Silicon C++")
        # The consumers follow the core/FastScan selection and report on their own.
        for openmp, reference in (("ON", "OFF"), ("OFF", "ON")):
            with self.subTest(openmp=openmp):
                entry = step(
                    macos, f"Test core and FastScan consumers (OpenMP {openmp})"
                )
                self.assertEqual(
                    entry["if"],
                    "${{ !cancelled() && (needs.changes.result != 'success' || "
                    "needs.changes.outputs.cpp_core == 'true') }}",
                )
                for option in (
                    f'-DWORK_DIR="$RUNNER_TEMP/rabitq-core-{openmp}"',
                    f"-DRABITQ_USE_OPENMP={openmp}",
                    f"-DRABITQ_RUN_REFERENCE_TESTS={reference}",
                    "-DRABITQ_INTEGRATIONS=PACKAGE",
                    "-P tests/core_consumer/run.cmake",
                ):
                    self.assertIn(option, entry["run"])
        # The job runs on `cpp`, so no path may select the consumers without it.
        tracked = subprocess.check_output(
            ["git", "-C", str(ROOT), "ls-files"], text=True
        ).splitlines()
        for path in tracked:
            selected = classify([path])
            self.assertTrue("cpp_core" not in selected or "cpp" in selected, path)

    def test_compiling_unix_jobs_restore_a_compiler_cache(self):
        workflow = load_workflow("test.yaml")
        (restore,) = [
            entry
            for entry in yaml.safe_load(
                (ROOT / ".github/actions/setup-ccache/action.yml").read_text()
            )["runs"]["steps"]
            if "uses" in entry
        ]
        (save,) = [
            entry
            for entry in yaml.safe_load(
                (ROOT / ".github/actions/save-ccache/action.yml").read_text()
            )["runs"]["steps"]
            if "uses" in entry
        ]
        # Pull requests only restore, so they cannot evict the cache saved from main.
        self.assertTrue(restore["uses"].startswith("actions/cache/restore@"))
        self.assertTrue(save["uses"].startswith("actions/cache/save@"))
        self.assertEqual(
            save["if"], "github.event_name == 'push' && github.ref == 'refs/heads/main'"
        )
        self.assertEqual(
            save["with"],
            {"path": restore["with"]["path"], "key": restore["with"]["key"]},
        )
        self.assertIn("${{ github.sha }}", restore["with"]["key"])
        self.assertTrue(
            restore["with"]["key"].startswith(restore["with"]["restore-keys"])
        )
        keys = []
        for name, job_data in workflow["jobs"].items():
            commands = runs(job_data)
            compiles = any(
                "cmake --build" in run or "tests/core_consumer/run.cmake" in run
                for run in commands
            )
            if not compiles or job_data["runs-on"].startswith("windows"):
                continue
            setups = uses(job_data, "./.github/actions/setup-ccache")
            # run.cmake disables native tuning; direct source configurations must say so.
            portable = all(
                "-DRABITQ_ENABLE_NATIVE_OPTIMIZATION=OFF" in run
                for run in commands
                if re.search(r"cmake\s+-S\s+\.\s", run)
            )
            with self.subTest(job=name):
                if not portable:
                    # ccache keys -march=native literally; another CPU could reuse it.
                    self.assertEqual(setups, [])
                    continue
                self.assertEqual(len(setups), 1, "a compiling job must set up ccache")
                setup = setups[0]
                position = steps(job_data).index(setup)
                first_build = next(
                    index
                    for index, entry in enumerate(steps(job_data))
                    if "cmake" in entry.get("run", "")
                    and ("-S " in entry["run"] or "run.cmake" in entry["run"])
                )
                self.assertLess(position, first_build)
                # Saving after every build step keeps all of the job's compilations.
                saves = uses(job_data, "./.github/actions/save-ccache")
                self.assertEqual(saves, [steps(job_data)[-1]], "save ccache last")
                self.assertIn("!cancelled()", saves[0]["if"])
                keys.append((job_data["runs-on"], setup["with"]["key"]))
        self.assertTrue(keys)
        self.assertEqual(
            uses(job(workflow, "ubuntu"), "./.github/actions/setup-ccache"), []
        )
        for workflow_path in (ROOT / ".github").rglob("*.y*ml"):
            with self.subTest(file=workflow_path.name):
                self.assertNotIn("actions/cache@", workflow_path.read_text())

    def test_consumer_isa_probe_runs_per_compiler_under_its_required_name(self):
        workflow = load_workflow("test.yaml")
        # Branch rules require this name, so only the summary may carry it.
        self.assertEqual(
            job(workflow, "consumer-isa-result")["name"], "Consumer ISA probe"
        )
        probe = job(workflow, "consumer-isa")
        self.assertEqual(probe["name"], "Consumer ISA probe (${{ matrix.compiler }})")
        self.assertEqual(
            probe["strategy"],
            {"fail-fast": False, "matrix": {"compiler": ["gcc", "clang"]}},
        )
        # A leg or step that may fail would still report success to the summary.
        for entry in (probe, *steps(probe)):
            self.assertNotIn("continue-on-error", entry)
        check = step(
            probe, "Check consumer ISA divergence, and public Eigen includes with GCC"
        )
        self.assertIn(" --compiler ${{ matrix.compiler }} ", check["run"])
        # No other job runs the checker's own tests.
        tests = step(probe, "Test the checker")
        self.assertEqual(tests["if"], "matrix.compiler == 'gcc'")
        self.assertEqual(
            tests["run"], "python3 -m unittest discover -s scripts/consumer_isa"
        )
        # Both artifacts are needed to update the allowlists and for the probe metric.
        (upload,) = uses(probe, "actions/upload-artifact")
        self.assertEqual(upload["if"], "${{ !cancelled() }}")
        self.assertEqual(
            upload["with"]["name"], "consumer-isa-lists-${{ matrix.compiler }}"
        )
        self.assertEqual(
            upload["with"]["path"].splitlines(),
            [
                "${{ runner.temp }}/consumer-isa/*_allowlist.txt",
                "${{ runner.temp }}/consumer-isa/report.json",
            ],
        )
        # The unpacked tools are cached under the archive's digest, which a miss verifies.
        (restore,) = uses(probe, "actions/cache/restore")
        (save,) = uses(probe, "actions/cache/save")
        self.assertIn("${{ env.LLVM_SHA256 }}", restore["with"]["key"])
        self.assertEqual(restore["with"]["path"], "${{ runner.temp }}/llvm")
        self.assertEqual(save["with"]["path"], restore["with"]["path"])
        self.assertEqual(
            save["with"]["key"], "${{ steps.llvm.outputs.cache-primary-key }}"
        )
        self.assertEqual(restore["id"], "llvm")
        # One leg saves, and before the check, whose failure must not lose the cache.
        self.assertEqual(
            save["if"],
            "steps.llvm.outputs.cache-hit != 'true' && matrix.compiler == 'gcc'",
        )
        self.assertLess(steps(probe).index(save), steps(probe).index(check))
        (install,) = [
            entry for entry in steps(probe) if "curl " in entry.get("run", "")
        ]
        self.assertEqual(
            install["env"], {"CACHE_HIT": "${{ steps.llvm.outputs.cache-hit }}"}
        )
        self.assertIn(
            'echo "$LLVM_SHA256  $RUNNER_TEMP/llvm.tar.xz" | sha256sum --check',
            install["run"],
        )
        self.assertRegex(probe["env"]["LLVM_SHA256"], r"^[0-9a-f]{64}$")

    def test_consumer_reference_ownership_preserves_integration_checks(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            log = root / "calls.bin"
            for tool in ("cmake", "ctest"):
                helper = root / tool
                helper.write_text(
                    r"""#!/usr/bin/env bash
set -euo pipefail
# CMake emits nonempty arguments here; a double NUL separates invocations.
printf '%s\0' "${0##*/}" "$@" >> "$CONSUMER_TRACE"
printf '\0' >> "$CONSUMER_TRACE"
args=("$@")
for ((i = 0; i + 1 < ${#args[@]}; ++i)); do
    case "${args[i]}" in
        --prefix) mkdir -p "${args[i+1]}" ;;
        -B)
            case "${args[i+1]##*/}" in
                invalid-python) printf '%s\n' 'requires RABITQ_BUILD_INDEX=ON' >&2; exit 1 ;;
                invalid-index) printf '%s\n' 'requires RABITQ_BUILD_FASTSCAN=ON' >&2; exit 1 ;;
                invalid-openmp) printf '%s\n' 'ANN indexes require RABITQ_USE_OPENMP=ON' >&2; exit 1 ;;
                invalid-ivf-ssd) printf '%s\n' 'RABITQ_BUILD_IVF_SSD requires RABITQ_BUILD_INDEX=ON' >&2; exit 1 ;;
                missing-components)
                    printf 'component %s\n' \
                        'fastscan is not installed: -DRABITQ_BUILD_FASTSCAN=ON' \
                        'index is not installed: -DRABITQ_BUILD_INDEX=ON' \
                        'ivf_ssd is not installed: -DRABITQ_BUILD_IVF_SSD=ON' \
                        'typo does not exist' >&2
                    exit 1 ;;
            esac ;;
        --test-dir)
            if [[ "${args[i+1]##*/}" == producer && "${FAIL_REFERENCE:-0}" == 1 ]]; then
                exit 7
            fi ;;
    esac
done
"""
                )
                helper.chmod(0o755)
            all_methods = {"ADD_SUBDIRECTORY", "FETCHCONTENT", "PACKAGE"}
            for index, (
                openmp,
                reference,
                component,
                integrations,
                expected,
                fail,
            ) in enumerate(
                [
                    (
                        "ON",
                        "OFF",
                        None,
                        None,
                        {"core": "OFF", "fastscan": "OFF"},
                        False,
                    ),
                    ("OFF", "ON", None, None, {"core": "OFF", "fastscan": "ON"}, False),
                    ("ON", None, None, None, {"core": "OFF", "fastscan": "ON"}, False),
                    ("OFF", "OFF", "core", None, {"core": "OFF"}, False),
                    ("ON", None, "core", None, {"core": "ON"}, False),
                    ("OFF", "ON", "fastscan", None, {"fastscan": "ON"}, False),
                    ("OFF", "ON", "fastscan", None, {"fastscan": "ON"}, True),
                    (
                        "ON",
                        "OFF",
                        None,
                        "ALL",
                        {"core": "OFF", "fastscan": "OFF"},
                        False,
                    ),
                    (
                        "OFF",
                        "ON",
                        None,
                        "PACKAGE",
                        {"core": "OFF", "fastscan": "ON"},
                        False,
                    ),
                    ("ON", "OFF", "core", "PACKAGE", {"core": "OFF"}, False),
                ]
            ):
                methods = {"PACKAGE"} if integrations == "PACKAGE" else all_methods
                with self.subTest(
                    openmp=openmp,
                    reference=reference,
                    component=component,
                    integrations=integrations,
                    fail=fail,
                ):
                    log.unlink(missing_ok=True)
                    command = [
                        "cmake",
                        f"-DRABITQ_SOURCE_DIR={ROOT}",
                        f"-DWORK_DIR={root / str(index)}",
                        f"-DCMAKE_COMMAND={root / 'cmake'}",
                        f"-DCMAKE_CTEST_COMMAND={root / 'ctest'}",
                        f"-DRABITQ_USE_OPENMP={openmp}",
                    ]
                    if reference is not None:
                        command.append(f"-DRABITQ_RUN_REFERENCE_TESTS={reference}")
                    if component is not None:
                        command.append(f"-DRABITQ_COMPONENT={component}")
                    if integrations is not None:
                        command.append(f"-DRABITQ_INTEGRATIONS={integrations}")
                    result = subprocess.run(
                        [*command, "-P", str(ROOT / "tests/core_consumer/run.cmake")],
                        env=dict(
                            os.environ,
                            CONSUMER_TRACE=str(log),
                            FAIL_REFERENCE=str(int(fail)),
                        ),
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    self.assertEqual(result.returncode == 0, not fail, result.stderr)
                    if fail:
                        self.assertIn("Command failed (7)", result.stderr)
                        continue
                    calls = [
                        record.decode().split("\0")
                        for record in log.read_bytes().split(b"\0\0")
                        if record
                    ]
                    producers = {}
                    tests = []
                    for tool, *args in calls:
                        if tool == "cmake" and "-B" in args:
                            build = Path(args[args.index("-B") + 1])
                            if build.name == "producer":
                                producers[build.parent.name] = next(
                                    arg.split("=", 1)[1]
                                    for arg in args
                                    if arg.startswith("-DRABITQ_BUILD_TESTS=")
                                )
                        if tool == "ctest":
                            tests.append(Path(args[args.index("--test-dir") + 1]))
                    self.assertEqual(producers, expected)
                    self.assertEqual(
                        {path.parent.name for path in tests if path.name == "producer"},
                        {name for name, enabled in expected.items() if enabled == "ON"},
                    )
                    for name in expected:
                        self.assertEqual(
                            {
                                path.name
                                for path in tests
                                if path.parent.name == name and path.name != "producer"
                            },
                            methods,
                        )
                    self.assertEqual(
                        any(path.name == "benchmark" for path in tests),
                        "core" in expected,
                    )

    def test_component_partition_rejects_unknown_or_empty_selection(self):
        with tempfile.TemporaryDirectory() as directory:
            for option, value, message in (
                (
                    "RABITQ_COMPONENT",
                    "unknown",
                    "RABITQ_COMPONENT must be core or fastscan",
                ),
                ("RABITQ_COMPONENT", "", "RABITQ_COMPONENT must be core or fastscan"),
                (
                    "RABITQ_INTEGRATIONS",
                    "FETCHCONTENT",
                    "RABITQ_INTEGRATIONS must be ALL or PACKAGE",
                ),
                (
                    "RABITQ_INTEGRATIONS",
                    "",
                    "RABITQ_INTEGRATIONS must be ALL or PACKAGE",
                ),
            ):
                with self.subTest(option=option, value=value):
                    result = subprocess.run(
                        [
                            "cmake",
                            f"-DRABITQ_SOURCE_DIR={ROOT}",
                            f"-DWORK_DIR={directory}",
                            f"-D{option}={value}",
                            "-P",
                            str(ROOT / "tests/core_consumer/run.cmake"),
                        ],
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn(message, result.stderr)
                    self.assertFalse(list(Path(directory).iterdir()))

    def test_documentation_summary_is_available_for_non_doc_prs(self):
        workflow = load_workflow("docs.yml")
        triggers = workflow["on"]
        for event in triggers.values():
            if isinstance(event, dict):
                self.assertNotIn("paths", event)
                self.assertNotIn("paths-ignore", event)
        self.assertIn("pull_request", triggers)
        self.assertIn("workflow_dispatch", triggers)
        self.assertEqual(
            job(workflow, "changes")["uses"], "./.github/workflows/changes.yml"
        )
        build = job(workflow, "build")
        self.assertEqual(needs(build), ["changes"])
        self.assertIn("needs.changes.outputs.docs == 'true'", build["if"])
        self.assertIn("needs.changes.result != 'success'", build["if"])
        self.assertIn("github.event_name == 'push'", build["if"])
        self.assertEqual(classify(["docs/docs/installation.md"]), {"docs"})


if __name__ == "__main__":
    unittest.main()
