"""Alternate two commands, retain raw evidence, and compare output fingerprints."""

import argparse
import csv
import hashlib
import io
import json
import math
import os
import platform
import shlex
import shutil
import statistics
import subprocess
import time
from pathlib import Path

# Replaced in each command by the run's evidence prefix, e.g. ``.../pair-0-before``.
OUTPUT_TOKEN = "{output}"


def records(text):
    rows = list(
        csv.DictReader(
            io.StringIO(
                "\n".join(
                    line for line in text.splitlines() if not line.startswith("#")
                )
            )
        )
    )
    if (
        not rows
        or not {"operation", "repetition", "operations", "hash", "ns_per_operation"}
        <= rows[0].keys()
    ):
        raise ValueError("Command did not produce hot-path benchmark CSV")
    return rows


def metadata(text):
    return [line[1:].strip() for line in text.splitlines() if line.startswith("#")]


def fingerprint(rows):
    return [(r["operation"], r["repetition"], r["operations"], r["hash"]) for r in rows]


def parse_cpus(text):
    """CPU list syntax such as ``6-9,20``."""
    cpus = set()
    for part in filter(None, text.split(",")):
        first, _, last = part.partition("-")
        cpus.update(range(int(first), int(last or first) + 1))
    return sorted(cpus)


def cpu_times(cpus, stat=None):
    """Busy and total jiffies per CPU from /proc/stat, or from its text in ``stat``."""
    times = {}
    if stat is None:
        stat = Path("/proc/stat").read_text()
    for line in stat.splitlines():
        name, *fields = line.split()
        if name.startswith("cpu") and name[3:].isdigit() and int(name[3:]) in cpus:
            values = list(map(int, fields))
            idle = values[3] + (values[4] if len(values) > 4 else 0)  # idle + iowait
            times[int(name[3:])] = (sum(values[:8]) - idle, sum(values[:8]))
    return times


def busy_fractions(before, after):
    """Busy share per CPU between two samples; CPUs whose counters did not advance are left out."""
    result = {}
    for cpu, (busy, total) in after.items():
        if cpu in before and total > before[cpu][1]:
            result[cpu] = (busy - before[cpu][0]) / (total - before[cpu][1])
    return result


def busy_reasons(cpus, before, after, when, max_busy):
    """Busy shares of ``cpus`` and why the run is invalid: a CPU busy or never sampled."""
    fractions = busy_fractions(before, after)
    reasons = []
    for cpu in cpus:
        if cpu not in fractions:
            reasons.append(f"cpu {cpu} not sampled {when} the run")
        elif fractions[cpu] > max_busy:
            reasons.append(f"cpu {cpu} {fractions[cpu]:.0%} busy {when} the run")
    return fractions, reasons


def well_formed(ids, distances):
    """Distinct IDs, nondecreasing distances, and kNoId (-1) exactly with +inf."""
    values = [float.fromhex(d) for d in distances]
    found = [i for i in ids if i != "-1"]
    return (
        len(found) == len(set(found))
        and all(a <= b for a, b in zip(values, values[1:]))
        and all((i == "-1") == (v == math.inf) for i, v in zip(ids, values))
    )


def tie_compatible(before_ids, before_distances, after_ids, after_distances):
    """Whether two top-k lists differ only as two correct answers can when distances tie.

    The reported distances must be bit-identical position by position. Grouped by distance,
    each group must hold the same IDs on both sides, except the group of the k-th distance:
    points tied there with points outside both lists may be kept differently. This is a
    result-level check only. Reported distances of quantized indexes are estimates, and
    whether a query met a real tie, such as equal centroid distances in routing, has to be
    diagnosed query by query. Lists that no correct search returns (repeated IDs, unsorted
    distances, padding other than kNoId with +inf) are never compatible.
    """
    if before_distances != after_distances or not (
        well_formed(before_ids, before_distances)
        and well_formed(after_ids, after_distances)
    ):
        return False
    groups = {}
    for position, distance in enumerate(before_distances):
        groups.setdefault(distance, []).append(position)
    for distance, positions in groups.items():
        if distance != before_distances[-1] and {before_ids[p] for p in positions} != {
            after_ids[p] for p in positions
        }:
            return False
    return True


def first_difference(before_path, after_path):
    """Differing queries of two driver result files, each classified with tie_compatible.

    Each line holds a query number, k IDs, then the k distances the index reported, as
    hexadecimal floats (compared as text, so bit for bit).
    """
    if not before_path.exists() or not after_path.exists():
        return None
    before_lines = before_path.read_text().splitlines()
    after_lines = after_path.read_text().splitlines()
    differing = []
    for before, after in zip(before_lines, after_lines):
        if before != after:
            b, a = before.split(","), after.split(",")
            k, after_k = (len(b) - 1) // 2, (len(a) - 1) // 2
            differing.append(
                {
                    "query": int(b[0]),
                    "tie_compatible": b[0] == a[0]
                    and len(a) == len(b)
                    and tie_compatible(
                        b[1 : 1 + k], b[1 + k :], a[1 : 1 + k], a[1 + k :]
                    ),
                    "before_ids": b[1 : 1 + k],
                    "after_ids": a[1 : 1 + after_k],
                    "before_distances": [float.fromhex(x) for x in b[1 + k :]],
                    "after_distances": [float.fromhex(x) for x in a[1 + after_k :]],
                }
            )
    if not differing and len(before_lines) == len(after_lines):
        return None
    incompatible = [d for d in differing if not d["tie_compatible"]]
    return {
        "differing_queries": [d["query"] for d in differing],
        "tie_compatible_queries": [
            d["query"] for d in differing if d["tie_compatible"]
        ],
        "row_counts": [len(before_lines), len(after_lines)],
        "first": differing[0] if differing else None,
        "first_incompatible": incompatible[0] if incompatible else None,
    }


def median_or_none(values):
    return statistics.median(values) if values else None


def summarize(runs, samples):
    """Per-operation paired ratios after/before over valid pairs, plus latency tails.

    ``samples[(pair, version)][operation]`` holds that run's CSV rows. A pair is valid
    when both of its runs succeeded and neither was marked invalid.
    """
    valid = {}
    for run in runs:
        valid.setdefault(run["pair"], []).append(
            run["returncode"] == 0 and run["valid"]
        )
    summary = {}
    for pair in sorted(valid):
        if not (len(valid[pair]) == 2 and all(valid[pair])):
            continue
        before, after = samples[(pair, "before")], samples[(pair, "after")]
        for operation in before.keys() & after.keys():
            entry = summary.setdefault(operation, {"pairs": []})
            row = {"pair": pair}
            for version, rows in (
                ("before", before[operation]),
                ("after", after[operation]),
            ):
                row[f"{version}_ns"] = statistics.median(
                    float(r["ns_per_operation"]) for r in rows
                )
                cycles = [
                    float(r["user_cycles"]) / float(r["operations"])
                    for r in rows
                    if float(r.get("user_cycles", -1)) >= 0
                ]
                row[f"{version}_cycles"] = (
                    statistics.median(cycles) if len(cycles) == len(rows) else None
                )
                for column in ("call_p50_ns", "call_p99_ns", "call_max_ns"):
                    if column in rows[0]:
                        reduce = max if column == "call_max_ns" else statistics.median
                        row[f"{version}_{column}"] = reduce(
                            float(r[column]) for r in rows
                        )
            row["ratio"] = row["after_ns"] / row["before_ns"]
            if row["before_cycles"] and row["after_cycles"] is not None:
                row["cycles_ratio"] = row["after_cycles"] / row["before_cycles"]
            entry["pairs"].append(row)
    for entry in summary.values():
        ratios = [p["ratio"] for p in entry["pairs"]]
        cycles = [p["cycles_ratio"] for p in entry["pairs"] if "cycles_ratio" in p]
        entry.update(
            {
                "valid_pairs": len(ratios),
                "ratio_median": statistics.median(ratios),
                "ratio_min": min(ratios),
                "ratio_max": max(ratios),
                "after_slower_pairs": sum(r > 1 for r in ratios),
                "cycles_pairs": len(cycles),
                "cycles_ratio_median": median_or_none(cycles),
                "cycles_after_higher_pairs": sum(r > 1 for r in cycles)
                if cycles
                else None,
            }
        )
        for version in ("before", "after"):
            for column in ("call_p50_ns", "call_p99_ns", "call_max_ns"):
                values = [
                    p[f"{version}_{column}"]
                    for p in entry["pairs"]
                    if f"{version}_{column}" in p
                ]
                if values:
                    reduce = max if column == "call_max_ns" else statistics.median
                    entry[f"{version}_{column}"] = reduce(values)
    return summary


def executable_record(command):
    path = shutil.which(command[0])
    if path is None:
        return {"command": command[0], "sha256": None}
    return {
        "path": os.path.realpath(path),
        "sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--before", required=True, help="command, parsed without a shell"
    )
    parser.add_argument(
        "--after",
        help="command, parsed without a shell; omit for an A/A run of --before",
    )
    parser.add_argument("--pairs", type=int, default=3)
    parser.add_argument(
        "--output", type=Path, required=True, help="new evidence directory"
    )
    parser.add_argument(
        "--notes", required=True, help="revisions, compiler/flags and NUMA policy"
    )
    parser.add_argument(
        "--provenance",
        type=Path,
        action="append",
        default=[],
        help="build record to copy into the evidence directory; repeatable",
    )
    parser.add_argument(
        "--host-command",
        help="command, parsed without a shell, whose output is kept before and after each run",
    )
    parser.add_argument(
        "--pinned-cpus", default="", help="CPUs that must be idle before each run"
    )
    parser.add_argument(
        "--sibling-cpus",
        default="",
        help="CPUs that must stay idle before and during each run, e.g. SMT siblings",
    )
    parser.add_argument("--max-busy", type=float, default=0.10)
    parser.add_argument(
        "--max-load", type=float, help="largest one-minute load average before a run"
    )
    parser.add_argument("--idle-window", type=float, default=1.0)
    args = parser.parse_args()
    if args.pairs < 1:
        parser.error("--pairs must be positive")
    if args.idle_window < 0:
        parser.error("--idle-window must not be negative")
    pinned, siblings = parse_cpus(args.pinned_cpus), parse_cpus(args.sibling_cpus)
    watched = sorted(set(pinned) | set(siblings))
    missing = set(watched) - cpu_times(set(watched)).keys()
    if missing:
        parser.error(f"CPUs not in /proc/stat: {sorted(missing)}")
    args.output.mkdir(parents=True, exist_ok=False)
    cpuinfo = Path("/proc/cpuinfo")
    commands = {"before": shlex.split(args.before)}
    commands["after"] = shlex.split(args.after) if args.after else commands["before"]
    report = {
        "mode": "ab" if args.after else "aa",
        "platform": platform.platform(),
        "cpu": platform.processor(),
        "affinity": sorted(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else None,
        "notes": args.notes,
        "commands": commands,
        "executables": {v: executable_record(c) for v, c in commands.items()},
        "provenance": {},
        "validity": {
            "pinned_cpus": pinned,
            "sibling_cpus": siblings,
            "max_busy": args.max_busy,
            "max_load": args.max_load,
            "idle_window": args.idle_window,
        },
        "environment": {
            key: os.environ.get(key)
            for key in (
                "OMP_NUM_THREADS",
                "OMP_PROC_BIND",
                "OMP_PLACES",
                "OMP_DYNAMIC",
                "MKL_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                # Spinning idle OpenMP workers add user-mode cycles between calls.
                "OMP_WAIT_POLICY",
                "GOMP_SPINCOUNT",
                "KMP_BLOCKTIME",
            )
        },
        "runs": [],
        "mismatches": [],
        "status": "running",
    }
    if cpuinfo.exists():
        (args.output / "cpuinfo.txt").write_text(cpuinfo.read_text())
    for source in args.provenance:
        target = args.output / f"provenance-{len(report['provenance'])}-{source.name}"
        shutil.copyfile(source, target)
        report["provenance"][str(source)] = {
            "copy": target.name,
            "sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
        }
    samples = {}
    medians = {"before": {}, "after": {}}

    def save():
        (args.output / "results.json").write_text(json.dumps(report, indent=2) + "\n")

    def host(prefix, when):
        if args.host_command:
            with prefix.with_suffix(f".host-{when}.txt").open("w") as output:
                subprocess.run(
                    shlex.split(args.host_command),
                    stdout=output,
                    stderr=subprocess.STDOUT,
                    check=False,
                )

    save()
    try:
        for pair in range(args.pairs):
            fingerprints = {}
            for version in (
                ("before", "after") if pair % 2 == 0 else ("after", "before")
            ):
                prefix = args.output / f"pair-{pair}-{version}"
                command = [
                    part.replace(OUTPUT_TOKEN, str(prefix))
                    for part in commands[version]
                ]
                host(prefix, "before")
                idle_before = cpu_times(set(watched))
                time.sleep(args.idle_window if watched else 0)
                idle_busy, reasons = busy_reasons(
                    watched,
                    idle_before,
                    cpu_times(set(watched)),
                    "before",
                    args.max_busy,
                )
                load = float(Path("/proc/loadavg").read_text().split()[0])
                if args.max_load is not None and load > args.max_load:
                    reasons.append(f"load average {load} before the run")
                during = cpu_times(set(siblings))
                start = time.time()
                # Stream into files so failures/interruptions retain partial output.
                with (
                    prefix.with_suffix(".csv").open("w") as stdout,
                    prefix.with_suffix(".stderr").open("w") as stderr,
                ):
                    result = subprocess.run(
                        command,
                        stdout=stdout,
                        stderr=stderr,
                        check=False,
                    )
                end = time.time()
                sibling_busy, during_reasons = busy_reasons(
                    siblings, during, cpu_times(set(siblings)), "during", args.max_busy
                )
                reasons += during_reasons
                host(prefix, "after")
                report["runs"].append(
                    {
                        "pair": pair,
                        "version": version,
                        "start": start,
                        "end": end,
                        "returncode": result.returncode,
                        "load_before": load,
                        "idle_busy": idle_busy,
                        "sibling_busy": sibling_busy,
                        "valid": not reasons,
                        "invalid_reasons": reasons,
                    }
                )
                save()
                if result.returncode:
                    raise RuntimeError(f"{version} failed; inspect {prefix}.stderr")
                text = prefix.with_suffix(".csv").read_text()
                rows = records(text)
                report["runs"][-1]["metadata"] = metadata(text)
                fingerprints[version] = fingerprint(rows)
                by_operation = {}
                for row in rows:
                    by_operation.setdefault(row["operation"], []).append(row)
                    if not reasons:  # medians_ns pools valid runs only
                        medians[version].setdefault(row["operation"], []).append(
                            float(row["ns_per_operation"])
                        )
                samples[(pair, version)] = by_operation
            if fingerprints["before"] != fingerprints["after"]:
                # Record and continue: results may legitimately differ on exact ties.
                differing = [
                    {"before": b, "after": a}
                    for b, a in zip(fingerprints["before"], fingerprints["after"])
                    if b != a
                ]
                report["mismatches"].append(
                    {
                        "pair": pair,
                        "first_row": differing[0] if differing else None,
                        "row_counts": [
                            len(fingerprints["before"]),
                            len(fingerprints["after"]),
                        ],
                        "results": first_difference(
                            Path(f"{args.output / f'pair-{pair}-before'}.results"),
                            Path(f"{args.output / f'pair-{pair}-after'}.results"),
                        ),
                    }
                )
                save()
        report["medians_ns"] = {
            v: {op: statistics.median(xs) for op, xs in ops.items()}
            for v, ops in medians.items()
        }
        report["summary"] = summarize(report["runs"], samples)
        # Every operation needs all its pairs valid, or the summary rests on fewer.
        operations = {op for ops in samples.values() for op in ops}
        report["insufficient"] = {
            op: report["summary"].get(op, {}).get("valid_pairs", 0)
            for op in sorted(operations)
            if report["summary"].get(op, {}).get("valid_pairs", 0) < args.pairs
        }
        if report["mismatches"]:
            report["status"] = "mismatch"
        elif report["insufficient"]:
            report["status"] = "insufficient"
        else:
            report["status"] = "passed"
    except BaseException as error:
        report["status"] = "failed"
        report["error"] = str(error)
        raise
    finally:
        save()
    print(json.dumps(report["summary"], indent=2))
    # 2 stays argparse's usage error, which writes no results.json.
    return {"insufficient": 3, "mismatch": 4}.get(report["status"], 0)


if __name__ == "__main__":
    raise SystemExit(main())
