"""Consumer ISA probe and public-header Eigen check.

Run through scripts/check-consumer-isa.sh; see docs/development/consumer-isa.md#consumer-isa-probe.

A consumer that compiles RaBitQ-Library headers in translation units with different
ISA flags gets one weak (COMDAT) copy of each inline function per unit, and the linker
keeps one of them for the whole program. Two cases are checked, with GCC 14 and
Clang 23, comparing a baseline x86-64 copy with an AVX-512 copy:

  consumer  probe units (probes.py, plus one unit per group generated from the
            installed header list, so every installed header is compiled; GCC also
            emits every inline non-template function there) compiled generic and
            with AVX-512 flags, probes at -O2 and the generated units at -O3.
  library   each generic library source, compiled with the build's own flags (the
            copy in the static archive) and again with AVX-512 flags appended (the
            copy a consumer unit making the same instantiation would emit), so every
            inline function the library emits out of line needs no list.

A weak function diverges when a generic copy and an AVX-512 copy from the same
compiler differ and the AVX-512 one contains zmm, an opmask register, any
EVEX-encoded instruction or a VEX-encoded ymm instruction while the generic one has
none. A copy includes the local functions it reaches through code (clones, OpenMP
bodies, static helpers), and copies from different units are compared, as the linker
may pair them. Only functions defined in installed RaBitQ-Library headers count,
including the vendored Eigen; functions of the C++ standard library (also
when instantiated over library types), of private src/ headers and of namespaces
that only library sources create do not.
The result must equal isa_allowlist.txt: a new divergence fails, and so does an
allowlisted one that no longer diverges. Since 0.10 the list is empty, and
test_check.py keeps it so: a divergence is fixed, not listed.

The Eigen check lists installed non-detail headers whose include closure reaches
rabitqlib/third/Eigen and compares them with eigen_allowlist.txt the same way; that
list is empty too.

--compiler runs one compiler's half, as each CI job does: copies of different
compilers are never compared with each other, so the two halves together find what
a full run finds. The Eigen check uses GCC's preprocessor and belongs to its half.
"""

import argparse
import collections
import concurrent.futures
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
from probes import GROUP_FLAGS, GROUP_HEADERS, PROBES  # noqa: E402

ISA_ALLOWLIST = HERE / "isa_allowlist.txt"
EIGEN_ALLOWLIST = HERE / "eigen_allowlist.txt"
COMPILERS = {
    "gcc": (os.environ.get("CONSUMER_ISA_GCC", "g++-14"), "14"),
    "clang": (os.environ.get("CONSUMER_ISA_CLANG", "clang++-23"), "23"),
}
AVX512 = "-mavx512f -mavx512bw -mavx512dq -mavx512vl -mavx2 -mfma".split()
PROBE_FLAGS = [
    "-std=c++17",
    "-O2",
    "-DEIGEN_MAX_ALIGN_BYTES=64",
    "-DEIGEN_MAX_STATIC_ALIGN_BYTES=64",
]
# Same ISA flag pattern as scripts/check-isa-symbols.sh.
ISA_FLAG = re.compile(r"^(-m(avx|fma|sse|popcnt|bmi|f16c|arch=)|/arch:|-march=)")
# llvm-objdump: GNU objdump takes minutes on objects with thousands of sections.
OBJDUMP = os.environ.get("CONSUMER_ISA_OBJDUMP", "llvm-objdump-23")
# Raw bytes fill a fixed-width column: a long instruction leaves no space before the tab.
INSN = re.compile(r"^\s*([0-9a-f]+):\s((?:[0-9a-f]{2} )*[0-9a-f]{2}) *\t(.*)$")
GNU_INSN = re.compile(r"^\s+[0-9a-f]+:\t")
LOCATION = re.compile(r"^(?:inlined by )?(/.*?):\d+")
PREFIXES = r"^(?:(?:67|2e|3e|64|65|26|36|f2|f3|66|f0|4[0-9a-f]) )*"
EVEX = re.compile(PREFIXES + "62 ")
VEX = re.compile(PREFIXES + "(?:c4|c5) ")
CXXFILT = os.environ.get("CONSUMER_ISA_CXXFILT", "llvm-cxxfilt-23")
SYMBOL = re.compile(r"^([0-9a-f]+) (.{7}) (\S+)\t([0-9a-f]+) (?:\.hidden )?(\S+)$")
LABEL = re.compile(r"^([0-9a-f]+) <(.+)>:$")
RELOC = re.compile(r"^\s+[0-9a-f]+:\s+R_X86_64_\w+\s+(\S+?)(?:([+-])0x([0-9a-f]+))?$")
# The address llvm-objdump resolves for a branch operand or a RIP-relative comment.
BRANCH = re.compile(r"^(?:call|j)\w*\s+(?:0x)?[0-9a-f]+ <([^>+]+)")
ADDRESS_COMMENT = re.compile(r"#\s+(?:0x)?[0-9a-f]+ <([^>+]+)")
SECTION = "Disassembly of section "
# Outermost namespaces whose functions are not checked: the C++ standard library
# (its instantiations over library types included) and the global namespace, which
# only system headers use here.
EXTERNAL = {"std", "__gnu_cxx", "__cxxabiv1", ""}
# The generated coverage units emit every vendored inline function their headers
# define, called by RaBitQ-Library code or not, so vendored functions count only
# where a probe or a library source emits them.
VENDORED = {"Eigen"}
# Namespaces the installed headers define. Library sources may wrap vendored code in
# private namespaces (src/simd/matrix_kernels.hpp, src/core/rotator.cpp,
# src/core/rabitq_impl.cpp and src/utils/space.cpp rename Eigen,
# src/index/ivf/hnswlib.hpp renames the uninstalled hnswlib), which no consumer can emit.
INSTALLED_NAMESPACES = {"rabitqlib"} | VENDORED


def run(cmd, **kwargs):
    return subprocess.run(
        [str(c) for c in cmd], capture_output=True, text=True, check=True, **kwargs
    ).stdout


def compile_unit(cmd, cwd=None):
    result = subprocess.run(
        [str(c) for c in cmd], cwd=cwd, capture_output=True, text=True
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"compilation failed: {shlex.join(map(str, cmd))}\n{result.stderr[-4000:]}"
        )


def check_tools(compilers):
    for name, (cxx, major) in compilers.items():
        if shutil.which(cxx) is None:
            sys.exit(f"error: {cxx} was not found (set CONSUMER_ISA_{name.upper()})")
        found = run([cxx, "-dumpversion"]).strip().split(".")[0]
        if found != major:
            sys.exit(f"error: {cxx} is version {found}; the allowlist is for {major}")
    for tool, variable in ((OBJDUMP, "OBJDUMP"), (CXXFILT, "CXXFILT")):
        if shutil.which(tool) is None:
            sys.exit(f"error: {tool} was not found (set CONSUMER_ISA_{variable})")


TOOLCHAIN_LINE = re.compile(r"^# toolchain: (.+)$", re.M)
# GCC's -dumpversion may print the major version alone.
VERSION_OPTION = {"gcc": "-dumpfullversion", "clang": "-dumpversion"}


def compiler_versions(compilers):
    """Exact release of each compiler, as the allowlist header records them."""
    return {
        name: run([cxx, VERSION_OPTION[name]]).strip()
        for name, (cxx, _) in compilers.items()
    }


def format_versions(versions):
    return ", ".join(f"{name} {version}" for name, version in versions.items())


def recorded_versions(path):
    """The compiler releases a list records, or None when it records none."""
    match = TOOLCHAIN_LINE.search(path.read_text()) if path.exists() else None
    return dict(re.findall(r"(\w+) ([^\s,]+)", match.group(1))) if match else None


def differs(found, recorded):
    """Whether a compiler of this run is not the recorded release."""
    return any(recorded.get(name) != version for name, version in found.items())


def toolchain_error(found, recorded, allow_mismatch):
    """Why the run must fail when its compilers differ from the recorded ones."""
    if recorded is None or allow_mismatch or not differs(found, recorded):
        return None
    return (
        f"error: {ISA_ALLOWLIST.relative_to(ROOT)} was generated with "
        f"{format_versions(recorded)}, but this run uses {format_versions(found)}.\n"
        "Other compiler releases inline and vectorize differently, so the comparison "
        "would report differences that come from the toolchain alone.\n"
        "Use the CI toolchain (docs/development/consumer-isa.md#consumer-isa-probe), or pass "
        "--allow-toolchain-mismatch for a result that is only a reference; the "
        "Consumer ISA probe job in CI decides. To move to new compiler releases, "
        "follow the upgrade steps in the same section; this run still writes the "
        "lists it finds to its work directory."
    )


def toolchain(compilers):
    """First version line of each tool whose output the allowlist depends on."""
    tools = [cxx for cxx, _ in compilers.values()] + [OBJDUMP, CXXFILT]
    lines = [run([t, "--version"]).splitlines() for t in tools]
    return [
        next((line.strip() for line in out if "version" in line), out[0].strip())
        for out in lines
    ]


def configure(work, jobs, compilers):
    """NATIVE=OFF builds: the first compiler's (GCC's unless Clang runs alone) is
    built and installed, the other only configured."""
    generator = ["-G", "Ninja"] if shutil.which("ninja") else []
    for name, (cxx, _) in compilers.items():
        run(
            [
                "cmake",
                "-S",
                ROOT,
                "-B",
                work / f"build-{name}",
                *generator,
                f"-DCMAKE_CXX_COMPILER={cxx}",
                "-DCMAKE_BUILD_TYPE=Release",
                "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON",
                "-DRABITQ_ENABLE_NATIVE_OPTIMIZATION=OFF",
                "-DRABITQ_BUILD_IVF_SSD=ON",
                "-DRABITQ_BUILD_TESTS=OFF",
                "-DRABITQ_BUILD_SAMPLES=OFF",
                "-DRABITQ_BUILD_PYTHON_BINDINGS=OFF",
            ]
        )
    build = work / f"build-{next(iter(compilers))}"
    run(["cmake", "--build", build, "--parallel", str(jobs)])
    shutil.rmtree(work / "install", ignore_errors=True)
    run(["cmake", "--install", build, "--prefix", work / "install"])
    return work / "install" / "include"


def group_of(header):
    return "omp" if header.parts[1] in ("index", "clustering") else "core"


def public_headers(include):
    """Installed rabitqlib headers, excluding vendored code, as include paths."""
    return sorted(
        path.relative_to(include)
        for path in (include / "rabitqlib").rglob("*.hpp")
        if "third" not in path.relative_to(include).parts
    )


def dependencies(cxx, flags, include, source):
    text = run([cxx, *flags, f"-I{include}", "-x", "c++", "-M", "-"], input=source)
    return {
        Path(p).resolve()
        for p in text.replace("\\\n", " ").split()[1:]
        if p.startswith("/")
    }


def check_eigen(include, headers):
    cxx = COMPILERS["gcc"][0]
    eigen = (include / "rabitqlib/third/Eigen").resolve()
    found = []
    for header in headers:
        if "detail" in header.parts:
            continue
        flags = ["-std=c++17", *GROUP_FLAGS[group_of(header)]]
        deps = dependencies(cxx, flags, include, f'#include "{header}"\n')
        if any(eigen in dep.parents for dep in deps):
            found.append(str(header))
    return found


# ---------------------------------------------------------------- object analysis


def disassemble(obj):
    """Each weak function's copy: (section, body, counts, own body, own counts).

    The copy includes the local functions it reaches through relocations, direct
    branches or RIP-relative addresses (GCC clones and .cold parts, OpenMP bodies,
    static helpers), since the
    linker keeps them with whichever copy of the weak function it picks. "Own" is the
    weak function's code alone, as the P0-2 probe measured it.
    """
    funcs = {}
    for line in run([OBJDUMP, "-t", obj]).splitlines():
        match = SYMBOL.match(line)
        if match and match.group(2)[6] == "F":
            funcs[match.group(5)] = dict(
                flags=match.group(2),
                section=match.group(3),
                start=int(match.group(1), 16),
                size=int(match.group(4), 16),
            )
    by_section = collections.defaultdict(list)
    for name, func in funcs.items():
        by_section[func["section"]].append(name)

    def local_function(section, offset):
        for name in by_section.get(section, ()):
            func = funcs[name]
            if func["flags"][0] == "l" and func["start"] <= offset < max(
                func["start"] + func["size"], func["start"] + 1
            ):
                return name
        return None

    code = collections.defaultdict(list)
    refs = collections.defaultdict(list)
    label = pending = None
    for line in run([OBJDUMP, "-d", "-r", obj]).splitlines():
        reloc = RELOC.match(line)
        # An address shown for an instruction is its real target only when no
        # relocation follows it; with one, it is a placeholder (often the next
        # function in the section) and the relocation names the target.
        if pending and not reloc:
            refs[label].append(pending)
        pending = None
        if line.startswith(SECTION):
            label = None
        elif match := LABEL.match(line):
            label = match.group(2)
        elif label is None:
            continue
        elif match := INSN.match(line):
            code[label].append(line)
            shown = BRANCH.match(match.group(3)) or ADDRESS_COMMENT.search(
                match.group(3)
            )
            if shown and shown.group(1) != label:
                pending = shown.group(1)
        elif match := reloc:
            name, sign, value = match.groups()
            if name in funcs:
                refs[label].append(name)
            elif value:  # Section symbol: the PC-relative field ends 4 bytes earlier.
                addend = int(value, 16) * (-1 if sign == "-" else 1)
                if target := local_function(name, addend + 4):
                    refs[label].append(target)
    if pending:
        refs[label].append(pending)

    # Aliases (for example C1/C2 constructors) share a start; llvm-objdump labels
    # the code with one of them.
    aliases = collections.defaultdict(list)
    for name, func in funcs.items():
        aliases[(func["section"], func["start"])].append(name)

    def group(name):
        return aliases[(funcs[name]["section"], funcs[name]["start"])]

    def lines_of(name):
        return max((code.get(n, []) for n in group(name)), key=len)

    def reached_locals(name):
        order, stack = [], [name]
        while stack:
            for target in (t for n in group(stack.pop()) for t in refs.get(n, ())):
                if target in funcs and funcs[target]["flags"][0] == "l":
                    if target not in order and target != name:
                        order.append(target)
                        stack.append(target)
        return order

    copies = {}
    for name, func in funcs.items():
        if func["flags"][1] != "w":
            continue
        own_body, own_stats = normalize(lines_of(name))
        bodies, stats = [own_body], dict(own_stats)
        for local in reached_locals(name):
            body, extra = normalize(lines_of(local))
            bodies.append(body)
            stats = {k: stats[k] + extra[k] for k in stats}
        copies[name] = (
            func["section"],
            "\n--\n".join(bodies),
            stats,
            own_body,
            own_stats,
        )
    return copies


def normalize(lines):
    """Placement-independent body text and instruction counts (P0-2 method)."""
    norm, stats = [], dict(n=0, zmm=0, ymm=0, k=0, evex=0, vex=0, vex_ymm=0)
    for line in lines:
        match = INSN.match(line)
        raw, asm = match.group(2) + " ", match.group(3)
        is_evex = EVEX.match(raw) is not None
        is_vex = not is_evex and VEX.match(raw) is not None
        stats["n"] += 1
        stats["zmm"] += "%zmm" in asm
        stats["ymm"] += "%ymm" in asm
        stats["k"] += re.search(r"%k[0-7]\b", asm) is not None
        stats["evex"] += is_evex
        stats["vex"] += is_vex
        stats["vex_ymm"] += is_vex and "%ymm" in asm
        asm = re.sub(r"\s*#.*$", "", asm)
        asm = re.sub(r"<[^>]*>", "<>", asm)
        asm = re.sub(r"\b(?:0x)?[0-9a-f]+ <>", "<>", asm)
        asm = re.sub(r"\.L\w+", ".L", asm)
        norm.append(" ".join(asm.split()))
    return "\n".join(norm), stats


def risky(stats):
    return stats["zmm"] + stats["k"] + stats["evex"] + stats["vex_ymm"]


def divergent(generic, avx512):
    """Bodies differ and only the AVX-512 copy has zmm/opmask/EVEX/VEX ymm."""
    return generic[1] != avx512[1] and risky(avx512[2]) > 0 and risky(generic[2]) == 0


def namespace(symbol):
    """Outermost namespace of a mangled function name; '' is the global namespace."""
    symbol = re.sub(r"^_ZT[hv](?:n?\d+_){1,2}", "_Z", symbol)  # Thunk prefixes.
    match = re.match(r"_ZZ?(N[rVKRO]*)?(St|S[absiod]|\d+)", symbol)
    if match is None:
        return None
    if match.group(2).startswith("S"):
        return "std"
    if not match.group(1):
        return ""
    return symbol[match.end() : match.end() + int(match.group(2))]


def definition_files(obj):
    """Map each code section to the file of its function's own code (the outermost
    frame at the entry). GNU objdump, since llvm-objdump lacks inline chains here."""
    files, section, chain = {}, None, None
    text = run(["objdump", "-d", "-l", "--inlines", "--no-show-raw-insn", obj])
    for line in text.splitlines():
        if line.startswith("Disassembly of section "):
            section, chain = line[len("Disassembly of section ") : -1], []
        elif chain is not None and section not in files:
            if GNU_INSN.match(line):
                files[section] = Path(chain[-1]).resolve() if chain else None
            elif match := LOCATION.match(line):
                chain.append(match.group(1))
    return files


def demangle(symbols):
    symbols = sorted(set(symbols))
    if not symbols:
        return {}
    text = run([CXXFILT], input="\n".join(symbols) + "\n")
    return dict(zip(symbols, text.splitlines()))


# --------------------------------------------------------------------- compilation


def probe_sources(work, headers):
    """Probe units: (id, fn, own, group, variant, source, extra flags by compiler)."""
    units = []
    for probe in PROBES:
        preamble = "#include <new>\n#include <vector>\n" + "".join(
            f'#include "rabitqlib/{h}"\n' for h in GROUP_HEADERS[probe["group"]]
        )
        for variant in ("call", "force"):
            body = probe[variant]
            if variant == "force" and not body:
                continue
            units.append(
                dict(probe, variant=variant, source=preamble + body + "\n", extra={})
            )
    # Coverage units, generated from the installed list so no header is missed: every
    # installed header of each group. GCC also emits every inline non-template function
    # they define (Clang has no such option). -O3, the CMake Release default: GCC's -O2
    # leaves most loops with a run-time trip count unvectorized.
    for group in ("core", "omp"):
        listed = [h for h in headers if group == "omp" or group_of(h) == "core"]
        units.append(
            dict(
                id=f"headers_{group}",
                fn="",
                own="",
                group=group,
                variant="call",
                source="".join(f'#include "{h}"\n' for h in listed),
                extra={"gcc": ["-O3", "-fkeep-inline-functions"], "clang": ["-O3"]},
            )
        )
    root = work / "probes"
    root.mkdir(parents=True, exist_ok=True)
    for unit in units:
        unit["path"] = root / f"{unit['id']}.{unit['variant']}.cpp"
        unit["path"].write_text(unit["source"])
    return units


def compile_probes(pool, work, include, units, compilers):
    jobs = []
    for unit in units:
        for name, (cxx, _) in compilers.items():
            for isa in ("generic", "avx512"):
                obj = work / "probes" / f"{unit['id']}.{unit['variant']}.{name}.{isa}.o"
                cmd = [
                    cxx,
                    *PROBE_FLAGS,
                    *GROUP_FLAGS[unit["group"]],
                    *unit["extra"].get(name, []),
                    *(AVX512 if isa == "avx512" else []),
                    f"-I{include}",
                    "-c",
                    unit["path"],
                    "-o",
                    obj,
                ]
                jobs.append(pool.submit(compile_unit, cmd))
    for job in jobs:
        job.result()


def library_units(work, compilers):
    """Generic library sources of each compiler's compilation database."""
    units = []
    for name in compilers:
        database = json.loads(
            (work / f"build-{name}" / "compile_commands.json").read_text()
        )
        for index, entry in enumerate(database):
            source = Path(entry["directory"], entry["file"]).resolve()
            if not source.is_relative_to(ROOT / "src") or source.suffix != ".cpp":
                continue
            args = list(entry.get("arguments") or shlex.split(entry["command"]))
            if any(ISA_FLAG.match(a) for a in args):
                continue
            units.append(
                dict(
                    compiler=name,
                    source=source,
                    args=args,
                    directory=entry["directory"],
                    index=index,
                )
            )
    return units


def compile_library(pool, work, units):
    root = work / "library"
    root.mkdir(parents=True, exist_ok=True)
    jobs = []
    for unit in units:
        for isa in ("generic", "avx512"):
            obj = (
                root
                / f"{unit['compiler']}.{unit['index']}.{unit['source'].stem}.{isa}.o"
            )
            args = list(unit["args"])
            args[args.index("-o") + 1] = str(obj)
            # DWARF 4: binutils 2.38 cannot read Clang 23's DWARF 5 line information.
            args += ["-g1", "-gdwarf-4", *(AVX512 if isa == "avx512" else [])]
            jobs.append(pool.submit(compile_unit, args, unit["directory"]))
    for job in jobs:
        job.result()


# ------------------------------------------------------------------------ analysis


def objects(work, probe_units, lib_units, compilers):
    """(kind, compiler, unit, isa, object) for every compiled object."""
    found = []
    for unit in probe_units:
        for name in compilers:
            for isa in ("generic", "avx512"):
                obj = work / "probes" / f"{unit['id']}.{unit['variant']}.{name}.{isa}.o"
                found.append(("consumer", name, unit, isa, obj))
    for unit in lib_units:
        stem = f"{unit['compiler']}.{unit['index']}.{unit['source'].stem}"
        for isa in ("generic", "avx512"):
            obj = work / "library" / f"{stem}.{isa}.o"
            found.append(("library", unit["compiler"], unit, isa, obj))
    return found


def origin(kind, unit):
    if kind == "consumer":
        return f"consumer:{unit['id']}"
    return f"library:{unit['source'].relative_to(ROOT)}"


def analyse(pool, installed, objs):
    copies = dict(
        zip((o[4] for o in objs), pool.map(disassemble, [o[4] for o in objs]))
    )

    # Scorecard metric (P0-2 method): probe targets whose own weak code diverges
    # between the generic and AVX-512 objects of one unit.
    own = {}
    for kind, compiler, unit, isa, obj in objs:
        if kind == "consumer" and unit["fn"] and isa == "generic":
            avx = copies[obj.with_name(obj.name.replace(".generic.", ".avx512."))]
            gen = copies[obj]
            for symbol in gen.keys() & avx.keys():
                g, a = gen[symbol], avx[symbol]
                if divergent((None, g[3], g[4]), (None, a[3], a[4])):
                    own.setdefault(symbol, set()).add(
                        (compiler, unit["fn"], unit["own"])
                    )
    names = demangle(list(own))
    targets = collections.defaultdict(set)
    for symbol, hits in own.items():
        for compiler, fn, pattern in hits:
            if pattern and re.search(pattern, names[symbol]):
                targets[fn].add(compiler)

    # Findings: the linker may pair any AVX-512 copy with any generic copy of the same
    # symbol, so compare across all objects of one compiler.
    copies_by_symbol = collections.defaultdict(lambda: {"clean": [], "risky": []})
    excluded = collections.Counter()
    for kind, compiler, unit, isa, obj in objs:
        coverage = kind == "consumer" and not unit["fn"]
        for symbol, (section, _, stats, _, _) in copies[obj].items():
            owner = namespace(symbol)
            if owner in EXTERNAL or (coverage and owner in VENDORED):
                continue
            if isa == "generic" and risky(stats) == 0:
                copies_by_symbol[(compiler, symbol)]["clean"].append(
                    (kind, unit, obj, section)
                )
            elif isa == "avx512" and risky(stats) > 0:
                copies_by_symbol[(compiler, symbol)]["risky"].append(
                    (kind, unit, obj, section)
                )
    divergent_symbols = {
        key: found
        for key, found in copies_by_symbol.items()
        if found["clean"] and found["risky"]
    }
    names = demangle(symbol for _, symbol in divergent_symbols)
    files = {}
    findings = {}
    for (compiler, symbol), found in divergent_symbols.items():
        reason = None
        if not any(c[0] == "consumer" for c in found["clean"] + found["risky"]):
            # Only library sources emit it: it may come from a private header or a
            # namespace only library sources create. Consumer units include only
            # installed and system headers.
            _, _, obj, section = next(c for c in found["clean"] if c[0] == "library")
            if namespace(symbol) not in INSTALLED_NAMESPACES:
                reason = "private namespace"
            else:
                if obj not in files:
                    files[obj] = definition_files(obj)
                path = files[obj].get(section)
                if path is None:
                    pass  # No line information: count it rather than hide it.
                elif path.is_relative_to(ROOT / "include"):
                    if path.relative_to(ROOT / "include") not in installed:
                        reason = "header not installed"
                else:
                    reason = "private source"
        if reason:
            excluded[reason] += 1
        else:
            # C1/C2 constructors and similar variants share a demangled name.
            findings.setdefault((compiler, names[symbol]), set()).update(
                origin(k, u) for k, u, _, _ in found["risky"]
            )
    p02_symbols = {demangled for demangled in demangle(list(own)).values()}
    return findings, targets, p02_symbols, excluded


# ------------------------------------------------------------------------ allowlists


def read_list(path):
    return (
        {
            line
            for line in path.read_text().splitlines()
            if line and not line.startswith("#")
        }
        if path.exists()
        else set()
    )


def write_list(path, header, entries):
    path.write_text(
        "".join(f"# {h}\n" if h else "#\n" for h in header)
        + "".join(f"{e}\n" for e in sorted(entries))
    )


ISA_HEADER = [
    "Weak functions whose generic and AVX-512 copies diverge, as",
    "<compiler><TAB><demangled symbol>. It must stay empty: fix a divergence",
    "instead of listing it (test_check.py checks). After a toolchain change,",
    "rewrite the toolchain line with ./scripts/check-consumer-isa.sh --update",
    "on the new CI toolchain, or apply the lists of its CI jobs with",
    "--update-from, and review the diff. See",
    "docs/development/consumer-isa.md#consumer-isa-probe.",
]

EIGEN_HEADER = [
    "Installed non-detail headers whose include closure reaches",
    "rabitqlib/third/Eigen. It must stay empty. Regenerate with",
    "  ./scripts/check-consumer-isa.sh --update",
    "or apply the list of GCC's CI job with --update-from. See",
    "docs/development/consumer-isa.md#consumer-isa-probe.",
]


def write_isa_list(path, versions, entries):
    header = [*ISA_HEADER, f"toolchain: {format_versions(versions)}"]
    write_list(path, header, entries)


def of_compilers(entries, compilers):
    return {entry for entry in entries if entry.split("\t", 1)[0] in compilers}


def update_allowlists(directory):
    """Write the lists a run left in its work directory to the allowlists.

    The ISA list holds the entries of the compilers its toolchain line names. They
    replace those compilers' entries and versions; another compiler's stay.
    """
    found = directory / ISA_ALLOWLIST.name
    versions = recorded_versions(found)
    others = COMPILERS.keys() - versions.keys()
    recorded = {**(recorded_versions(ISA_ALLOWLIST) or {}), **versions}
    write_isa_list(
        ISA_ALLOWLIST,
        {name: recorded[name] for name in COMPILERS if name in recorded},
        of_compilers(read_list(ISA_ALLOWLIST), others) | read_list(found),
    )
    updated = [ISA_ALLOWLIST]
    # Only a run that selected GCC has the Eigen list.
    if (directory / EIGEN_ALLOWLIST.name).exists():
        write_list(
            EIGEN_ALLOWLIST, EIGEN_HEADER, read_list(directory / EIGEN_ALLOWLIST.name)
        )
        updated.append(EIGEN_ALLOWLIST)
    print("updated " + " and ".join(str(p.relative_to(ROOT)) for p in updated))


def compare_list(title, expected, actual):
    new, stale = sorted(actual - expected), sorted(expected - actual)
    for label, entries in (
        ("not in the allowlist", new),
        ("allowlisted but no longer found; remove", stale),
    ):
        if entries:
            print(f"error: {title}: {len(entries)} {label}:", file=sys.stderr)
            for entry in entries:
                print(f"  {entry}", file=sys.stderr)
    return not new and not stale


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("work_dir", type=Path, nargs="?")
    parser.add_argument(
        "--update", action="store_true", help="rewrite the allowlists from the result"
    )
    parser.add_argument(
        "--update-from",
        type=Path,
        action="append",
        metavar="DIR",
        help="rewrite the allowlists from the lists an earlier run left in DIR, such "
        "as a downloaded CI artifact, without running the check; may be repeated",
    )
    parser.add_argument(
        "--compiler",
        choices=list(COMPILERS),
        help="run one compiler's half; --update then keeps the other's entries",
    )
    parser.add_argument("--jobs", type=int, default=os.cpu_count())
    parser.add_argument(
        "--allow-toolchain-mismatch",
        action="store_true",
        help="run with compilers other than the recorded ones (reference result)",
    )
    args = parser.parse_args()
    if args.update_from:
        if args.update or args.compiler or args.work_dir:
            parser.error(
                "--update-from cannot be combined with --update, --compiler or WORK_DIR"
            )
        for directory in args.update_from:  # All of them, before any is applied.
            if not recorded_versions(directory / ISA_ALLOWLIST.name):
                sys.exit(f"error: {directory} holds no list this check wrote")
        for directory in args.update_from:
            update_allowlists(directory)
        return
    if args.work_dir is None:
        parser.error("the following arguments are required: work_dir")
    compilers = {
        name: compiler
        for name, compiler in COMPILERS.items()
        if args.compiler in (None, name)
    }
    work = args.work_dir.resolve()
    work.mkdir(parents=True, exist_ok=True)
    check_tools(compilers)
    versions = compiler_versions(compilers)
    recorded = recorded_versions(ISA_ALLOWLIST)
    mismatch = toolchain_error(versions, recorded, args.allow_toolchain_mismatch)
    if mismatch:
        print(mismatch, file=sys.stderr, flush=True)

    started = time.monotonic()

    def phase(name):
        print(f"[{time.monotonic() - started:6.0f} s] {name}", flush=True)

    phase("configure, build and install")
    include = configure(work, args.jobs, compilers).resolve()
    headers = public_headers(include)
    installed = {p.relative_to(include) for p in include.rglob("*") if p.is_file()}

    eigen = None  # The Eigen check uses GCC's preprocessor.
    if "gcc" in compilers:
        phase("Eigen include check")
        eigen = set(check_eigen(include, headers))
    with concurrent.futures.ThreadPoolExecutor(args.jobs) as pool:
        phase("compile consumer probe units")
        probe_units = probe_sources(work, headers)
        compile_probes(pool, work, include, probe_units, compilers)
        phase("compile library sources")
        lib_units = library_units(work, compilers)
        compile_library(pool, work, lib_units)
        phase("compare copies")
        findings, targets, p02_symbols, excluded = analyse(
            pool, installed, objects(work, probe_units, lib_units, compilers)
        )
    phase("done")

    entries = {f"{c}\t{s}" for c, s in findings}
    by_kind = collections.Counter(
        kind
        for origins in findings.values()
        for kind in {o.split(":", 1)[0] for o in origins}
    )

    def per_compiler(count):
        return ", ".join(f"{name} {count(name)}" for name in compilers)

    report = [
        f"probe targets={len({p['fn'] or p['id'] for p in PROBES})} "
        f"units={len(probe_units)} library sources={len(lib_units)}",
        f"targets whose own weak code diverges (probe-list metric): {len(targets)} "
        f"({per_compiler(lambda name: sum(name in c for c in targets.values()))})",
        f"distinct divergent weak symbols in target units (P0-2 count): "
        f"{len(p02_symbols)}",
        f"allowlist entries: {len(entries)} "
        f"({per_compiler(lambda name: sum(c == name for c, _ in findings))}); "
        f"found by consumer units {by_kind['consumer']}, "
        f"library sources {by_kind['library']}",
        f"excluded divergent copies: {dict(excluded)}",
        *(
            []
            if eigen is None
            else [
                f"public headers including Eigen: {len(eigen)} of "
                f"{sum('detail' not in h.parts for h in headers)} non-detail headers"
            ]
        ),
        *(f"tool: {line}" for line in toolchain(compilers)),
    ]
    print("\n".join(report))
    (work / "report.json").write_text(
        json.dumps(
            dict(
                report=report,
                targets={k: sorted(v) for k, v in sorted(targets.items())},
                findings=[
                    dict(compiler=c, symbol=s, origins=sorted(o))
                    for (c, s), o in sorted(findings.items())
                ],
                **({} if eigen is None else dict(eigen=sorted(eigen))),
            ),
            indent=1,
        )
    )

    # The lists this run found, for updating the allowlists from a CI artifact
    # (--update-from). A work directory reused after a run that selected GCC must
    # not keep that run's Eigen list.
    write_isa_list(work / ISA_ALLOWLIST.name, versions, entries)
    if eigen is None:
        (work / EIGEN_ALLOWLIST.name).unlink(missing_ok=True)
    else:
        write_list(work / EIGEN_ALLOWLIST.name, EIGEN_HEADER, eigen)
    if mismatch:
        sys.exit(mismatch)
    if args.update:
        update_allowlists(work)
        return
    expected = read_list(ISA_ALLOWLIST)
    expected -= of_compilers(expected, COMPILERS.keys() - compilers.keys())
    ok = compare_list("consumer ISA probe", expected, entries)
    if eigen is not None:
        ok &= compare_list("Eigen include check", read_list(EIGEN_ALLOWLIST), eigen)
    if not ok:
        print(
            "Fix the divergence: the allowlists must stay empty. To remove stale "
            "entries or record a new toolchain, run ./scripts/check-consumer-isa.sh "
            "--update with the CI toolchain and commit the diff; on a host without that "
            "toolchain, apply the lists the CI jobs upload with --update-from "
            "(docs/development/consumer-isa.md#consumer-isa-probe). The lists this run found are in "
            f"{work}.",
            file=sys.stderr,
        )
        if args.compiler:
            print(
                "They hold this compiler's entries; --update-from applies them, also "
                f"from the CI artifact consumer-isa-lists-{args.compiler}.",
                file=sys.stderr,
            )
        if recorded and differs(versions, recorded):
            print(
                f"note: this run used {format_versions(versions)}, not the recorded "
                f"{format_versions(recorded)}; differences may come from the "
                "toolchain alone.",
                file=sys.stderr,
            )
        sys.exit(1)
    print(
        "consumer ISA probe and Eigen include check passed"
        if eigen is not None
        else "consumer ISA probe passed"
    )


if __name__ == "__main__":
    main()
