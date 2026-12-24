"""Unit tests for the consumer ISA check's classifier and allowlist comparison."""

import collections
import concurrent.futures
import contextlib
import io
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import check
from check import (
    AVX512,
    COMPILERS,
    OBJDUMP,
    compare_list,
    disassemble,
    divergent,
    namespace,
    normalize,
    toolchain_error,
)

# llvm-objdump -d lines, assembled with GNU as.
SSE_XMM = "       0: 0f 10 07                     \tmovups\t(%rdi), %xmm0"
VEX_SCALAR = "       3: c5 fa 10 07                  \tvmovss\t(%rdi), %xmm0"
VEX_YMM = "       7: c5 fc 10 07                  \tvmovups\t(%rdi), %ymm0"
VEX3_YMM = "       b: c4 e2 7d 18 07               \tvbroadcastss\t(%rdi), %ymm0"
EVEX_XMM = "      10: 62 f1 7c 08 10 07            \tvmovups\t(%rdi), %xmm0"
EVEX_ZMM = "      16: 67 62 f1 7c 48 10 07         \tvmovups\t(%edi), %zmm0"
OPMASK = "      1d: c5 f8 92 c8                  \tkmovw\t%eax, %k1"
RET = "      21: c3                           \tretq"
# Ten bytes fill the byte column: no space before the tab.
EVEX_LONG = (
    "      db: 62 f1 64 18 57 15 00 00 00 00\tvxorps\t(%rip){1to4}, %xmm3, %xmm2"
)


def body(*lines):
    return (None, *normalize(list(lines)))


class ClassifierTest(unittest.TestCase):
    def test_encodings_are_counted_from_raw_bytes(self):
        cases = {
            SSE_XMM: dict(evex=0, vex=0, vex_ymm=0, zmm=0, k=0),
            VEX_SCALAR: dict(evex=0, vex=1, vex_ymm=0, zmm=0, k=0),
            VEX_YMM: dict(evex=0, vex=1, vex_ymm=1, zmm=0, k=0),
            VEX3_YMM: dict(evex=0, vex=1, vex_ymm=1, zmm=0, k=0),
            EVEX_XMM: dict(evex=1, vex=0, vex_ymm=0, zmm=0, k=0),
            EVEX_ZMM: dict(evex=1, vex=0, vex_ymm=0, zmm=1, k=0),
            OPMASK: dict(evex=0, vex=1, vex_ymm=0, zmm=0, k=1),
            RET: dict(evex=0, vex=0, vex_ymm=0, zmm=0, k=0),
            EVEX_LONG: dict(evex=1, vex=0, vex_ymm=0, zmm=0, k=0),
        }
        for line, expected in cases.items():
            with self.subTest(line=line):
                stats = normalize([line])[1]
                self.assertEqual(stats["n"], 1)
                self.assertEqual({k: stats[k] for k in expected}, expected)

    def test_bodies_ignore_placement(self):
        jump = "      2a: e9 00 00 00 00               \tjmp\t0x2f <_Z1fv+0x2f>"
        moved = "      40: e9 00 00 00 00               \tjmp\t0x45 <_Z1fv+0x45>"
        load = (
            "      46: c5 fa 10 0d 00 00 00 00      \tvmovss\t(%rip), %xmm1  # 0x4e <x>"
        )
        self.assertEqual(normalize([jump, load])[0], normalize([moved, load])[0])

    def test_des9_criterion(self):
        generic = body(SSE_XMM)
        self.assertFalse(divergent(generic, body(SSE_XMM)))
        # VEX scalar/xmm differences alone are accepted.
        self.assertFalse(divergent(generic, body(VEX_SCALAR)))
        for risky in (VEX_YMM, VEX3_YMM, EVEX_XMM, EVEX_ZMM, OPMASK, EVEX_LONG):
            with self.subTest(avx512=risky):
                self.assertTrue(divergent(generic, body(risky)))
                # Only a risk the generic copy does not already have counts.
                self.assertFalse(divergent(body(risky, SSE_XMM), body(risky)))


# llvm-objdump -t and -d -r output for a weak function W (C2) with an alias W1 (C1)
# and local functions in .text: A (named relocation from W), C (section symbol +
# addend from W), D (unrelocated RIP-relative lea in A), E (unrelocated call in D,
# followed by a label), F (unrelocated jump on the last line, from E) and B, which
# follows A and is only the placeholder target of A's relocated tail jump.
SYMBOLS = """\
0000000000000000 l     F .text\t000000000000000c A
000000000000000c l     F .text\t0000000000000006 B
0000000000000012 l     F .text\t0000000000000001 C
0000000000000013 l     F .text\t0000000000000001 F
0000000000000014 l     F .text\t0000000000000005 D
0000000000000019 l     F .text\t0000000000000002 E
0000000000000000  w    F .text.W\t000000000000000d W
0000000000000000  w    F .text.W\t000000000000000d W1
"""
DISASSEMBLY = """\
Disassembly of section .text.W:

0000000000000000 <W>:
       0: e8 00 00 00 00               \tcallq\t0x5 <W+0x5>
\t\t0000000000000001:  R_X86_64_PLT32\tA-0x4
       5: 48 8d 05 00 00 00 00         \tleaq\t(%rip), %rax  # 0xc <W+0xc>
\t\t0000000000000008:  R_X86_64_PC32\t.text+0xe
       c: c3                           \tretq

Disassembly of section .text:

0000000000000000 <A>:
       0: 48 8d 3d 0d 00 00 00         \tleaq\t0xd(%rip), %rdi  # 0x14 <D>
       7: e9 00 00 00 00               \tjmp\t0xc <B>
\t\t0000000000000008:  R_X86_64_PLT32\t_Unwind_Resume-0x4

000000000000000c <B>:
       c: 62 f1 7c 48 10 07            \tvmovups\t(%rdi), %zmm0

0000000000000012 <C>:
      12: c3                           \tretq

0000000000000013 <F>:
      13: c3                           \tretq

0000000000000014 <D>:
      14: e8 00 00 00 00               \tcallq\t0x19 <E>

0000000000000019 <E>:
      19: eb f8                        \tjmp\t0x13 <F>"""


class ReferenceTest(unittest.TestCase):
    def test_copies_include_exactly_the_reached_local_functions(self):
        def fake_run(cmd, **kwargs):
            return SYMBOLS if "-t" in cmd else DISASSEMBLY

        with mock.patch.object(check, "run", fake_run):
            copies = disassemble("unit.o")
        self.assertEqual(sorted(copies), ["W", "W1"])
        section, body, stats, own_body, _ = copies["W"]
        self.assertEqual(section, ".text.W")
        # W itself, then A, C, D, E and F; B is not reached.
        self.assertEqual(body.count("\n--\n"), 5)
        self.assertEqual(stats["zmm"], 0)
        self.assertEqual(stats["n"], 3 + 2 + 1 + 1 + 1 + 1)
        self.assertEqual(copies["W1"], copies["W"])


# Weak functions whose vector code sits in local functions they reach.
LOCAL_CODE = """
__attribute__((noinline)) static void scale(float* d, unsigned long n) {
    for (unsigned long i = 0; i < n; ++i) d[i] = d[i] * 2.0f + 1.0f;
}
namespace rabitqlib {
inline void via_static(float* d, unsigned long n) { scale(d, n); }
inline void via_openmp(float* d, long n) {
#pragma omp parallel for
    for (long i = 0; i < n; ++i) d[i] = d[i] * 2.0f + 1.0f;
}
}
void* keep[] = {(void*)&rabitqlib::via_static, (void*)&rabitqlib::via_openmp};
"""


@unittest.skipUnless(
    shutil.which(COMPILERS["gcc"][0]) and shutil.which(OBJDUMP),
    "needs GCC 14 and llvm-objdump-23",
)
class LocalCodeTest(unittest.TestCase):
    def test_reached_local_functions_belong_to_the_copy(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory, "unit.cpp")
            source.write_text(LOCAL_CODE)
            copies = {}
            for isa, flags in (("generic", []), ("avx512", AVX512)):
                obj = Path(directory, f"{isa}.o")
                subprocess.run(
                    [COMPILERS["gcc"][0], "-O3", "-fopenmp", *flags, "-c", source]
                    + ["-o", obj],
                    check=True,
                )
                copies[isa] = disassemble(obj)
        for name in ("_ZN9rabitqlib10via_staticEPfm", "_ZN9rabitqlib10via_openmpEPfl"):
            with self.subTest(name=name):
                generic, avx512 = copies["generic"][name], copies["avx512"][name]
                own = ((None, generic[3], generic[4]), (None, avx512[3], avx512[4]))
                self.assertFalse(divergent(*own))
                self.assertTrue(divergent(generic, avx512))


class NamespaceTest(unittest.TestCase):
    def test_outermost_namespace_of_mangled_functions(self):
        cases = {
            "_ZN9rabitqlib13normalize_vecIfEET_PKS1_S3_PS1_S1_m": "rabitqlib",
            "_ZNK9rabitqlib3LutIfE5resetEv": "rabitqlib",
            "_ZZN9rabitqlib6detail3fooEvENKUlvE_clEv": "rabitqlib",
            "_ZN5Eigen8internal4pabsIDv4_fEET_RKS3_": "Eigen",
            "_ZNSt6vectorIfSaIfEE14_M_fill_assignEmRKf": "std",
            "_ZNKSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEE4findEPKcmm": "std",
            "_ZSt8__rotateIPfET_S1_S1_S1_St26random_access_iterator_tag": "std",
            "_ZN9__gnu_cxx13new_allocatorIfE8allocateEmPKv": "__gnu_cxx",
            "_Z5probePKfm": "",
            "_ZThn8_N9rabitqlib6detail4Base3runEv": "rabitqlib",
            "_ZTv0_n24_N9rabitqlib6detail4Base3runEv": "rabitqlib",
        }
        for symbol, expected in cases.items():
            with self.subTest(symbol=symbol):
                self.assertEqual(namespace(symbol), expected)


class ToolchainTest(unittest.TestCase):
    def test_other_compiler_releases_stop_the_check(self):
        recorded = {"gcc": "14.2.0", "clang": "23.1.6"}
        other = {"gcc": "14.3.0", "clang": "23.1.6"}
        self.assertIsNone(toolchain_error(recorded, recorded, False))
        self.assertIsNone(toolchain_error(other, None, False))
        self.assertIsNone(toolchain_error(other, recorded, True))
        error = toolchain_error(other, recorded, False)
        self.assertIn("generated with gcc 14.2.0, clang 23.1.6, but", error)
        self.assertIn("this run uses gcc 14.3.0, clang 23.1.6.", error)
        # Either compiler's release counts, not only the first one's.
        other = {"gcc": "14.2.0", "clang": "23.1.7"}
        self.assertIsNone(toolchain_error(other, recorded, True))
        error = toolchain_error(other, recorded, False)
        self.assertIn("this run uses gcc 14.2.0, clang 23.1.7.", error)

    def test_one_compiler_is_compared_with_its_own_record(self):
        recorded = {"gcc": "14.2.0", "clang": "23.1.6"}
        self.assertIsNone(toolchain_error({"clang": "23.1.6"}, recorded, False))
        self.assertIsNone(toolchain_error({"gcc": "14.2.0"}, recorded, False))
        error = toolchain_error({"gcc": "14.3.0"}, recorded, False)
        self.assertIn("this run uses gcc 14.3.0.", error)
        error = toolchain_error({"clang": "23.1.7"}, recorded, False)
        self.assertIn("this run uses clang 23.1.7.", error)
        # A list that records no release of this compiler is not its baseline.
        self.assertIsNotNone(
            toolchain_error({"gcc": "14.2.0"}, {"clang": "23.1.6"}, False)
        )

    def test_an_unreadable_record_is_a_mismatch(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory, "isa_allowlist.txt")
            path.write_text("# toolchain: unknown\n")
            recorded = check.recorded_versions(path)
            path.write_text("# no record\n")
            self.assertIsNone(check.recorded_versions(path))
        self.assertIsNotNone(toolchain_error({"gcc": "14.2.0"}, recorded, False))

    def test_the_allowlists_are_empty(self):
        # Since 0.10 no installed header or library source may diverge, and no
        # non-detail header may include Eigen.
        self.assertEqual(check.read_list(check.ISA_ALLOWLIST), set())
        self.assertEqual(check.read_list(check.EIGEN_ALLOWLIST), set())

    def test_the_allowlist_records_its_toolchain(self):
        recorded = check.recorded_versions(check.ISA_ALLOWLIST)
        self.assertEqual(list(recorded), ["gcc", "clang"])
        for version in recorded.values():
            self.assertRegex(version, r"^\d+\.\d+\.\d+$")


class ConfigureTest(unittest.TestCase):
    def test_the_first_selected_compiler_is_built_and_installed(self):
        for selected, built in (
            (["gcc", "clang"], "gcc"),
            (["gcc"], "gcc"),
            (["clang"], "clang"),
        ):
            commands = []

            def record(cmd, **kwargs):
                commands.append([str(part) for part in cmd])

            with (
                self.subTest(selected=selected),
                tempfile.TemporaryDirectory() as directory,
                mock.patch.object(check, "run", record),
            ):
                work = Path(directory)
                include = check.configure(
                    work, 2, {name: COMPILERS[name] for name in selected}
                )
                self.assertEqual(include, work / "install" / "include")
                self.assertEqual(
                    [cmd[cmd.index("-B") + 1] for cmd in commands if "-S" in cmd],
                    [f"{work}/build-{name}" for name in selected],
                )
                self.assertEqual(
                    commands[-2:],
                    [
                        [
                            "cmake",
                            "--build",
                            f"{work}/build-{built}",
                            "--parallel",
                            "2",
                        ],
                        ["cmake", "--install", f"{work}/build-{built}"]
                        + ["--prefix", f"{work}/install"],
                    ],
                )


class SelectionTest(unittest.TestCase):
    """Each stage works on the compilers it is given, not on every known one."""

    CLANG = {"clang": ("clang-under-test", "23")}

    def test_tools_versions_and_report_use_the_given_compilers(self):
        calls = []

        def run(cmd, **kwargs):
            calls.append(tuple(cmd))
            return "tool version 1\n" if cmd[1] == "--version" else "23.1.6\n"

        with (
            mock.patch.object(check, "run", run),
            mock.patch.object(shutil, "which", lambda tool: tool),
        ):
            check.check_tools(self.CLANG)
            self.assertEqual(check.compiler_versions(self.CLANG), {"clang": "23.1.6"})
            self.assertEqual(check.toolchain(self.CLANG), ["tool version 1"] * 3)
            self.assertEqual(
                {cmd[0] for cmd in calls}, {"clang-under-test", OBJDUMP, check.CXXFILT}
            )
            calls.clear()
            self.assertEqual(list(check.compiler_versions(COMPILERS)), ["gcc", "clang"])
        self.assertEqual(
            calls,
            [
                (COMPILERS["gcc"][0], "-dumpfullversion"),
                (COMPILERS["clang"][0], "-dumpversion"),
            ],
        )

    def test_units_are_compiled_and_collected_for_the_given_compilers(self):
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            probe = dict(id="p", variant="call", group="core", extra={}, path="p.cpp")
            commands = []
            with (
                mock.patch.object(check, "compile_unit", commands.append),
                concurrent.futures.ThreadPoolExecutor(1) as pool,
            ):
                check.compile_probes(pool, work, work / "include", [probe], self.CLANG)
            self.assertEqual(
                [(cmd[0], cmd[-1].name) for cmd in commands],
                [
                    ("clang-under-test", "p.call.clang.generic.o"),
                    ("clang-under-test", "p.call.clang.avx512.o"),
                ],
            )

            # Only Clang's build tree exists, as in a Clang-only run.
            source = check.ROOT / "src/core/unit.cpp"
            (work / "build-clang").mkdir()
            (work / "build-clang/compile_commands.json").write_text(
                json.dumps(
                    [dict(directory=str(work), file=str(source), command="c++ -o o")]
                )
            )
            (unit,) = check.library_units(work, self.CLANG)
            self.assertEqual((unit["compiler"], unit["source"]), ("clang", source))
            found = check.objects(work, [probe], [unit], self.CLANG)
            self.assertEqual(
                [(kind, compiler, isa) for kind, compiler, _, isa, _ in found],
                [
                    ("consumer", "clang", "generic"),
                    ("consumer", "clang", "avx512"),
                    ("library", "clang", "generic"),
                    ("library", "clang", "avx512"),
                ],
            )


class AllowlistTest(unittest.TestCase):
    def check(self, expected, actual):
        with contextlib.redirect_stderr(io.StringIO()) as err:
            return compare_list("test", expected, actual), err.getvalue()

    def test_new_and_stale_entries_fail(self):
        self.assertEqual(self.check({"a", "b"}, {"b", "a"}), (True, ""))
        ok, err = self.check({"a"}, {"a", "b"})
        self.assertFalse(ok)
        self.assertIn("1 not in the allowlist", err)
        ok, err = self.check({"a", "b"}, {"a"})
        self.assertFalse(ok)
        self.assertIn("1 allowlisted but no longer found", err)


# What a full run finds in the fixture below; one compiler's half finds its part.
FINDINGS = {
    ("gcc", "rabitqlib::a()"): {"consumer:a"},
    ("gcc", "rabitqlib::b()"): {"library:src/b.cpp"},
    ("clang", "rabitqlib::a()"): {"consumer:a"},
    ("clang", "rabitqlib::c()"): {"consumer:c"},
}
TARGETS = {"a": {"gcc", "clang"}, "b": {"gcc"}, "c": {"clang"}}
VERSIONS = {"gcc": "14.2.0", "clang": "23.1.6"}
EIGEN = ["rabitqlib/core/query.hpp"]
ISA_LIST = """\
# Weak functions whose generic and AVX-512 copies diverge, as
# <compiler><TAB><demangled symbol>. It must stay empty: fix a divergence
# instead of listing it (test_check.py checks). After a toolchain change,
# rewrite the toolchain line with ./scripts/check-consumer-isa.sh --update
# on the new CI toolchain, or apply the lists of its CI jobs with
# --update-from, and review the diff. See
# docs/development/consumer-isa.md#consumer-isa-probe.
# toolchain: gcc 14.2.0, clang 23.1.6
clang\trabitqlib::a()
clang\trabitqlib::c()
gcc\trabitqlib::a()
gcc\trabitqlib::b()
"""
EIGEN_LIST = """\
# Installed non-detail headers whose include closure reaches
# rabitqlib/third/Eigen. It must stay empty. Regenerate with
#   ./scripts/check-consumer-isa.sh --update
# or apply the list of GCC's CI job with --update-from. See
# docs/development/consumer-isa.md#consumer-isa-probe.
rabitqlib/core/query.hpp
"""


class RunTest(unittest.TestCase):
    """main() with the builds and the object analysis replaced by a fixed result."""

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.isa = self.root / "isa_allowlist.txt"
        self.eigen = self.root / "eigen_allowlist.txt"
        self.isa.write_text(ISA_LIST)
        self.eigen.write_text(EIGEN_LIST)
        self.work = self.root / "work"

    def run_check(self, *options, findings=FINDINGS, versions=VERSIONS, work=None):
        """Return (exit status, stdout, stderr, compilers each stage received)."""
        stages = {}

        def stage(name, result=None):
            def stub(*args):
                stages[name] = list(args[-1])
                return result(*args) if result else None

            return stub

        def analyse(pool, installed, selected):
            return (
                {key: value for key, value in findings.items() if key[0] in selected},
                {
                    fn: found & set(selected)
                    for fn, found in TARGETS.items()
                    if found & set(selected)
                },
                set(),
                collections.Counter(),
            )

        stubs = dict(
            ROOT=self.root,
            ISA_ALLOWLIST=self.isa,
            EIGEN_ALLOWLIST=self.eigen,
            check_tools=stage("tools"),
            compiler_versions=stage(
                "versions", lambda selected: {name: versions[name] for name in selected}
            ),
            toolchain=stage(
                "report", lambda selected: [f"{name} tool" for name in selected]
            ),
            configure=stage("configure", lambda work, jobs, selected: work / "include"),
            public_headers=lambda include: [],
            check_eigen=stage("eigen", lambda include, headers: EIGEN),
            probe_sources=lambda work, headers: [],
            compile_probes=stage("probes"),
            library_units=stage("library", lambda work, selected: []),
            compile_library=lambda pool, work, units: None,
            objects=lambda work, probes, library, selected: list(selected),
            analyse=analyse,
        )
        argv = ["check.py", "--jobs", "1", *options, str(work or self.work)]
        out, err = io.StringIO(), io.StringIO()
        with (
            mock.patch.multiple(check, **stubs),
            mock.patch.object(sys, "argv", argv),
            contextlib.redirect_stdout(out),
            contextlib.redirect_stderr(err),
        ):
            try:
                check.main()
                status = 0
            except SystemExit as error:
                status = error.code
        return status, out.getvalue(), err.getvalue(), stages

    def test_full_run_checks_both_compilers_and_the_eigen_list(self):
        status, out, err, stages = self.run_check()
        self.assertEqual((status, err), (0, ""))
        for name in ("tools", "versions", "configure", "probes", "library", "report"):
            self.assertEqual(stages[name], ["gcc", "clang"], name)
        self.assertIn("eigen", stages)
        self.assertIn("(probe-list metric): 3 (gcc 2, clang 2)\n", out)
        self.assertIn("allowlist entries: 4 (gcc 2, clang 2); found by", out)
        self.assertIn("public headers including Eigen: 1 of 0 non-detail", out)
        self.assertTrue(
            out.endswith("consumer ISA probe and Eigen include check passed\n")
        )
        # The work directory receives the lists in the committed format.
        self.assertEqual((self.work / "isa_allowlist.txt").read_text(), ISA_LIST)
        self.assertEqual((self.work / "eigen_allowlist.txt").read_text(), EIGEN_LIST)
        report = json.loads((self.work / "report.json").read_text())
        self.assertEqual(list(report), ["report", "targets", "findings", "eigen"])
        self.assertEqual(
            report["targets"], {"a": ["clang", "gcc"], "b": ["gcc"], "c": ["clang"]}
        )

    def test_full_run_reports_new_and_stale_entries_of_both_compilers(self):
        found = dict(FINDINGS)
        del found["gcc", "rabitqlib::b()"]
        found["clang", "rabitqlib::d()"] = {"consumer:d"}
        status, _, err, _ = self.run_check(findings=found)
        self.assertEqual(status, 1)
        self.assertIn("1 not in the allowlist:\n  clang\trabitqlib::d()\n", err)
        self.assertIn("no longer found; remove:\n  gcc\trabitqlib::b()\n", err)
        # Either way of updating is named; a full run's lists hold both compilers.
        self.assertIn("--update with the CI toolchain", err)
        self.assertIn(
            "upload with --update-from (docs/development/consumer-isa.md#", err
        )
        self.assertNotIn("this compiler's entries", err)

    def test_one_compiler_runs_alone(self):
        for name, other in (("gcc", "clang"), ("clang", "gcc")):
            with self.subTest(compiler=name):
                # The other compiler's release is not looked up.
                versions = {name: VERSIONS[name]}
                status, out, err, stages = self.run_check(
                    "--compiler", name, versions=versions
                )
                self.assertEqual((status, err), (0, ""))
                for stage in ("tools", "versions", "configure", "probes", "library"):
                    self.assertEqual(stages[stage], [name], stage)
                self.assertIn(f"(probe-list metric): 2 ({name} 2)\n", out)
                self.assertIn(f"allowlist entries: 2 ({name} 2); found by", out)
                self.assertNotIn(other, out)
                self.assertEqual("eigen" in stages, name == "gcc")
                self.assertEqual("including Eigen" in out, name == "gcc")
                report = json.loads((self.work / "report.json").read_text())
                self.assertEqual("eigen" in report, name == "gcc")
                self.assertEqual(
                    {finding["compiler"] for finding in report["findings"]}, {name}
                )
                found = (self.work / "isa_allowlist.txt").read_text()
                self.assertIn(f"\n# toolchain: {name} {VERSIONS[name]}\n", found)
                self.assertEqual(
                    [line.split("\t")[0] for line in found.splitlines()[8:]],
                    [name, name],
                )
                # GCC's half leaves the Eigen list; Clang's removes the one above.
                self.assertEqual(
                    (self.work / "eigen_allowlist.txt").exists(), name == "gcc"
                )

    def test_one_compiler_ignores_the_entries_of_the_other(self):
        # Clang no longer finds c() and finds d(): neither concerns GCC's half.
        self.isa.write_text(
            ISA_LIST.replace("clang\trabitqlib::c()", "clang\trabitqlib::d()")
        )
        self.assertEqual(self.run_check("--compiler", "gcc")[0], 0)
        status, _, err, _ = self.run_check("--compiler", "clang")
        self.assertEqual(status, 1)
        self.assertIn("1 not in the allowlist:\n  clang\trabitqlib::c()\n", err)
        self.assertIn("no longer found; remove:\n  clang\trabitqlib::d()\n", err)
        self.assertNotIn("gcc\t", err)
        self.assertIn("--update-from applies them", err)
        self.assertIn("CI artifact consumer-isa-lists-clang.", err)
        # An entry of no known compiler is stale for either half.
        self.isa.write_text(ISA_LIST + "icc\trabitqlib::a()\n")
        for name in ("gcc", "clang"):
            status, _, err, _ = self.run_check("--compiler", name)
            self.assertEqual(status, 1)
            self.assertIn("no longer found; remove:\n  icc\trabitqlib::a()\n", err)

    def test_one_compiler_still_fails_on_its_own_entries(self):
        found = dict(FINDINGS)
        del found["gcc", "rabitqlib::b()"]
        status, _, err, _ = self.run_check("--compiler", "gcc", findings=found)
        self.assertEqual(status, 1)
        self.assertIn("no longer found; remove:\n  gcc\trabitqlib::b()\n", err)
        self.assertEqual(self.run_check("--compiler", "clang", findings=found)[0], 0)

    def test_the_eigen_list_is_compared_in_the_gcc_half_only(self):
        self.eigen.write_text(EIGEN_LIST + "rabitqlib/core/rotator.hpp\n")
        status, _, err, _ = self.run_check("--compiler", "gcc")
        self.assertEqual(status, 1)
        self.assertIn("Eigen include check: 1 allowlisted but no longer found", err)
        status, out, err, _ = self.run_check("--compiler", "clang")
        self.assertEqual((status, err), (0, ""))
        self.assertTrue(out.endswith("consumer ISA probe passed\n"))

    def test_one_compiler_checks_its_own_release(self):
        versions = {"gcc": "14.3.0", "clang": "23.1.6"}
        status, _, _, _ = self.run_check("--compiler", "clang", versions=versions)
        self.assertEqual(status, 0)
        status, _, err, _ = self.run_check("--compiler", "gcc", versions=versions)
        self.assertIn("generated with gcc 14.2.0, clang 23.1.6, but", status)
        self.assertIn("this run uses gcc 14.3.0.", status)
        self.assertIn("this run uses gcc 14.3.0.", err)
        # The lists are still written, recording the release that found them.
        found = (self.work / "isa_allowlist.txt").read_text()
        self.assertIn("\n# toolchain: gcc 14.3.0\n", found)
        # The same holds for Clang's half, and for Clang's release in a full run.
        versions = {"gcc": "14.2.0", "clang": "23.1.7"}
        status, _, _, _ = self.run_check("--compiler", "gcc", versions=versions)
        self.assertEqual(status, 0)
        status, _, err, _ = self.run_check("--compiler", "clang", versions=versions)
        self.assertIn("this run uses clang 23.1.7.", status)
        self.assertIn("this run uses clang 23.1.7.", err)
        found = (self.work / "isa_allowlist.txt").read_text()
        self.assertIn("\n# toolchain: clang 23.1.7\n", found)
        status, _, _, _ = self.run_check(versions=versions)
        self.assertIn("this run uses gcc 14.2.0, clang 23.1.7.", status)

    def test_update_rewrites_both_lists(self):
        found = dict(FINDINGS)
        del found["gcc", "rabitqlib::b()"]
        del found["clang", "rabitqlib::c()"]
        self.eigen.write_text(EIGEN_LIST + "rabitqlib/core/rotator.hpp\n")
        status, out, _, _ = self.run_check("--update", findings=found)
        self.assertEqual(status, 0)
        self.assertTrue(
            out.endswith("updated isa_allowlist.txt and eigen_allowlist.txt\n")
        )
        expected = ISA_LIST.replace("clang\trabitqlib::c()\n", "")
        self.assertEqual(
            self.isa.read_text(), expected.replace("gcc\trabitqlib::b()\n", "")
        )
        self.assertEqual(self.eigen.read_text(), EIGEN_LIST)

    def test_update_with_one_compiler_keeps_the_entries_of_the_other(self):
        found = dict(FINDINGS)
        del found["gcc", "rabitqlib::b()"]
        del found["clang", "rabitqlib::c()"]
        versions = {"gcc": "14.3.0", "clang": "23.1.7"}
        stale_eigen = EIGEN_LIST + "rabitqlib/core/rotator.hpp\n"
        self.eigen.write_text(stale_eigen)

        options = ("--update", "--allow-toolchain-mismatch", "--compiler")
        status, out, _, _ = self.run_check(
            *options, "clang", findings=found, versions=versions
        )
        self.assertEqual(status, 0)
        self.assertTrue(out.endswith("updated isa_allowlist.txt\n"))
        clang_updated = ISA_LIST.replace("clang\trabitqlib::c()\n", "").replace(
            "gcc 14.2.0, clang 23.1.6", "gcc 14.2.0, clang 23.1.7"
        )
        self.assertEqual(self.isa.read_text(), clang_updated)
        self.assertEqual(self.eigen.read_text(), stale_eigen)

        status, out, _, _ = self.run_check(
            *options, "gcc", findings=found, versions=versions
        )
        self.assertEqual(status, 0)
        self.assertTrue(
            out.endswith("updated isa_allowlist.txt and eigen_allowlist.txt\n")
        )
        self.assertEqual(
            self.isa.read_text(),
            clang_updated.replace("gcc\trabitqlib::b()\n", "").replace(
                "gcc 14.2.0, clang 23.1.7", "gcc 14.3.0, clang 23.1.7"
            ),
        )
        self.assertEqual(self.eigen.read_text(), EIGEN_LIST)

    def update_from(self, *directories, extra=()):
        """Return (exit status or message, stdout) of check.py --update-from ..."""
        argv = ["check.py", *extra]
        for directory in directories:
            argv += ["--update-from", str(directory)]
        stubs = dict(ROOT=self.root, ISA_ALLOWLIST=self.isa, EIGEN_ALLOWLIST=self.eigen)
        with (
            mock.patch.multiple(check, **stubs),
            mock.patch.object(sys, "argv", argv),
            contextlib.redirect_stdout(io.StringIO()) as out,
            contextlib.redirect_stderr(io.StringIO()),
        ):
            try:
                check.main()
                status = 0
            except SystemExit as error:
                status = error.code
        return status, out.getvalue()

    def halves(self):
        """The work directories of both halves, as each CI job uploads them."""
        halves = {name: self.root / name for name in ("gcc", "clang")}
        for name, directory in halves.items():
            self.assertEqual(self.run_check("--compiler", name, work=directory)[0], 0)
        return halves

    def test_update_from_two_halves_equals_a_full_update(self):
        halves = self.halves()
        stale = (
            ISA_LIST.replace("gcc 14.2.0, clang 23.1.6", "gcc 14.1.0, clang 23.1.5")
            .replace("clang\trabitqlib::c()", "clang\trabitqlib::d()")
            .replace("gcc\trabitqlib::b()\n", "")
        )
        self.isa.write_text(stale)
        self.eigen.write_text(EIGEN_LIST + "rabitqlib/core/rotator.hpp\n")
        status, out = self.update_from(halves["clang"], halves["gcc"])
        self.assertEqual(
            (status, out),
            (
                0,
                "updated isa_allowlist.txt\n"
                "updated isa_allowlist.txt and eigen_allowlist.txt\n",
            ),
        )
        self.assertEqual(self.isa.read_text(), ISA_LIST)
        self.assertEqual(self.eigen.read_text(), EIGEN_LIST)
        # Without a committed list, the versions still come out in the fixed order.
        self.isa.unlink()
        self.assertEqual(self.update_from(halves["clang"], halves["gcc"])[0], 0)
        self.assertEqual(self.isa.read_text(), ISA_LIST)

    def test_update_from_applies_all_directories_or_none(self):
        halves = self.halves()
        stale = ISA_LIST.replace("gcc\trabitqlib::b()\n", "")
        self.isa.write_text(stale)
        (self.root / "empty").mkdir()
        (self.root / "foreign").mkdir()
        (self.root / "foreign/isa_allowlist.txt").write_text("gcc\trabitqlib::e()\n")
        # A toolchain line that names no compiler release does not say whose entries
        # the list holds.
        (self.root / "unnamed").mkdir()
        (self.root / "unnamed/isa_allowlist.txt").write_text(
            "# toolchain: unknown\ngcc\trabitqlib::e()\n"
        )
        for bad in ("missing", "empty", "foreign", "unnamed"):
            with self.subTest(directory=bad):
                status, out = self.update_from(halves["gcc"], self.root / bad)
                self.assertIn(f"{bad} holds no list this check wrote", status)
                self.assertEqual((out, self.isa.read_text()), ("", stale))

    def test_update_from_takes_no_other_option(self):
        halves = self.halves()
        stale = ISA_LIST.replace("gcc\trabitqlib::b()\n", "")
        self.isa.write_text(stale)
        for extra in (["--update"], ["--compiler", "gcc"], [str(self.work)]):
            with self.subTest(extra=extra):
                status, _ = self.update_from(halves["gcc"], extra=extra)
                self.assertEqual((status, self.isa.read_text()), (2, stale))

    def test_a_run_needs_a_work_directory(self):
        with (
            mock.patch.object(sys, "argv", ["check.py", "--compiler", "gcc"]),
            contextlib.redirect_stderr(io.StringIO()) as err,
            self.assertRaises(SystemExit) as error,
        ):
            check.main()
        self.assertEqual(error.exception.code, 2)
        self.assertIn("the following arguments are required: work_dir", err.getvalue())


if __name__ == "__main__":
    unittest.main()
