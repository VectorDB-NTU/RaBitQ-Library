"""Unit tests for the consumer ISA check's classifier and allowlist comparison."""

import contextlib
import io
import shutil
import subprocess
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
        recorded = "gcc 14.2.0, clang 23.1.6"
        other = "gcc 14.3.0, clang 23.1.6"
        self.assertIsNone(toolchain_error(recorded, recorded, False))
        self.assertIsNone(toolchain_error(other, None, False))
        self.assertIsNone(toolchain_error(other, recorded, True))
        error = toolchain_error(other, recorded, False)
        self.assertIn("generated with gcc 14.2.0, clang 23.1.6", error)
        self.assertIn("this run uses gcc 14.3.0, clang 23.1.6", error)

    def test_the_allowlist_records_its_toolchain(self):
        recorded = check.recorded_versions(check.ISA_ALLOWLIST)
        self.assertRegex(recorded, r"^gcc \d+\.\d+\.\d+, clang \d+\.\d+\.\d+$")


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


if __name__ == "__main__":
    unittest.main()
