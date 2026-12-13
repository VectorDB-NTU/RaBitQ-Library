"""Smoke-test the facade driver on small synthetic data, without external datasets."""

import csv
import io
import random
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

DIM = 64
POINTS = 2000
QUERIES = 40


def write_vecs(path, rows, code):
    with path.open("wb") as output:
        for row in rows:
            output.write(struct.pack(f"<i{len(row)}{code}", len(row), *row))


def squared_l2(a, b):
    return sum((x - y) * (x - y) for x, y in zip(a, b))


def rows(stdout):
    lines = [line for line in stdout.splitlines() if not line.startswith("#")]
    return list(csv.DictReader(io.StringIO("\n".join(lines))))


def fnv1a(data, value=14695981039346656037):
    for byte in data:
        value = ((value ^ byte) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return value


def results_hash(path):
    """The driver's result hash, recomputed from a --results file: IDs, then distances."""
    ids, distances = [], []
    for number, line in enumerate(path.read_text().splitlines()):
        fields = line.split(",")
        assert int(fields[0]) == number and len(fields) == 21
        ids += map(int, fields[1:11])
        distances += [float.fromhex(value) for value in fields[11:]]
    value = fnv1a(struct.pack(f"<{len(ids)}q", *ids))
    return fnv1a(struct.pack(f"<{len(distances)}f", *distances), value)


def nearest_rank(ordered, percent):
    return ordered[max(-(-len(ordered) * percent // 100), 1) - 1]


def comment(stdout, key):
    for line in stdout.splitlines():
        if line.startswith(f"# {key}="):
            return float(line.split("=", 1)[1])
    raise AssertionError(f"{key} missing from output")


def check(executable, directory):
    generator = random.Random(42)
    base = [[generator.uniform(-1, 1) for _ in range(DIM)] for _ in range(POINTS)]
    queries = [[generator.uniform(-1, 1) for _ in range(DIM)] for _ in range(QUERIES)]
    truth = [
        sorted(range(POINTS), key=lambda i: squared_l2(query, base[i]))[:10]
        for query in queries
    ]
    centroids = base[:8]
    assignment = [
        [min(range(8), key=lambda c: squared_l2(point, centroids[c]))] for point in base
    ]
    files = {
        name: directory / name
        for name in ("base.fvecs", "query.fvecs", "truth.ivecs", "c.fvecs", "a.ivecs")
    }
    write_vecs(files["base.fvecs"], base, "f")
    write_vecs(files["query.fvecs"], queries, "f")
    write_vecs(files["truth.ivecs"], truth, "i")
    write_vecs(files["c.fvecs"], centroids, "f")
    write_vecs(files["a.ivecs"], assignment, "i")

    def run(*args, success=True):
        result = subprocess.run(
            [executable, *map(str, args)], capture_output=True, text=True, check=False
        )
        if success and result.returncode:
            raise AssertionError(f"{args} failed: {result.stderr}")
        return result

    def build(kind, name, *extra):
        output = directory / name
        result = run(
            "build", kind, "--base", files["base.fvecs"], "--output", output, *extra
        )
        row = rows(result.stdout)[0]
        assert row["operation"] == f"{kind}_build"
        assert int(row["hash"]) == fnv1a(output.read_bytes())
        return output

    searches = []
    cycles = {"opened": False, "positive": False}

    def search(kind, index, batch, param, threads, *extra):
        results = directory / f"results-{len(searches)}.csv"
        latency = directory / f"latency-{len(searches)}.csv"
        searches.append(results)
        result = run(
            "search",
            kind,
            "--index",
            index,
            "--queries",
            files["query.fvecs"],
            "--truth",
            files["truth.ivecs"],
            "--batch",
            batch,
            "--nprobe" if kind == "ivf" else "--ef",
            param,
            "--threads",
            threads,
            "--reps",
            2,
            "--results",
            results,
            "--latency",
            latency,
            *extra,
        )
        found = rows(result.stdout)
        # Call tails are nearest-rank percentiles of the raw call times of each repetition.
        raw = list(csv.DictReader(latency.read_text().splitlines()))
        for rep, row in enumerate(found):
            times = sorted(int(r["ns"]) for r in raw if r["repetition"] == str(rep))
            assert len(times) == int(row["calls"])
            assert sum(
                int(r["queries"]) for r in raw if r["repetition"] == str(rep)
            ) == int(row["operations"])
            assert float(row["call_p50_ns"]) == nearest_rank(times, 50)
            assert float(row["call_p99_ns"]) == nearest_rank(times, 99)
            assert float(row["call_max_ns"]) == times[-1]
            per_query = float(row["seconds"]) * 1e9 / int(row["operations"])
            assert abs(float(row["ns_per_operation"]) - per_query) <= 1e-6 * per_query
        assert len(found) == 2 and found[0]["hash"] == found[1]["hash"]
        # The hash covers every query's IDs and distances, as written to --results.
        assert int(found[0]["hash"]) == results_hash(results)
        # -1 when perf_event_open was refused, or for a multiplexed repetition.
        counted = "# cycles=user-mode" in result.stdout
        assert all(
            int(r["user_cycles"]) > 0 or int(r["user_cycles"]) == -1 for r in found
        )
        assert counted or all(int(r["user_cycles"]) == -1 for r in found)
        cycles["opened"] |= counted
        cycles["positive"] |= any(int(r["user_cycles"]) > 0 for r in found)
        return found[0], result.stdout

    # 256 clusters let a 40-query batch on one worker take blocked centroid routing,
    # while one query per call and two workers (20 queries each) take the per-query path.
    ivf = build("ivf", "trained.ivf", "--clusters", 256, "--nbits", 5, "--threads", 2)
    hashes = set()
    # 16 leaves a final call of 8 queries.
    for batch, threads, calls in (
        (1, 1, 40),
        (16, 1, 3),
        (QUERIES, 1, 1),
        (QUERIES, 2, 1),
    ):
        row, _ = search("ivf", ivf, batch, 8, threads)
        assert row["operation"] == f"ivf_search_b{batch}_p8_t{threads}"
        assert int(row["calls"]) == calls
        hashes.add(row["hash"])
    assert len(hashes) == 1, "batch size or thread count changed IVF results"
    row, stdout = search("ivf", ivf, 1, 1, 1)
    assert row["hash"] not in hashes, "probing 1 instead of 8 clusters changed nothing"
    assert " seed=42" in stdout
    row, _ = search("ivf", ivf, 1, 8, 1, "--max-queries", 10)
    assert row["operations"] == "10" and row["calls"] == "10"

    _, stdout = search("ivf", ivf, 1, 256, 1, "--base", files["base.fvecs"])
    recall = comment(stdout, "recall_at_10")
    assert recall >= 0.5
    assert comment(stdout, "tie_aware_recall_at_10") >= recall - 1e-9

    given = build(
        "ivf",
        "given.ivf",
        "--centroids",
        files["c.fvecs"],
        "--cluster-ids",
        files["a.ivecs"],
        "--routing",
        "flat",
    )
    _, stdout = search("ivf", given, 8, 8, 1)
    assert "clusters=8" in stdout and f"points={POINTS}" in stdout
    assert comment(stdout, "recall_at_10") >= 0.5

    for kind, extra in (("hnsw", ("--nbits", 5)), ("symqg", ())):
        index = build(kind, f"graph.{kind}", *extra)
        first, _ = search(kind, index, 1, 64, 1)
        second, stdout = search(kind, index, QUERIES, 64, 2)
        assert first["hash"] == second["hash"], f"{kind} results depend on batching"
        assert comment(stdout, "recall_at_10") >= 0.5
        narrow, _ = search(kind, index, QUERIES, 10, 1)
        assert narrow["hash"] != first["hash"], f"{kind} ignored --ef"
        loaded = rows(run("load", kind, "--index", index, "--reps", 2).stdout)
        assert [row["operation"] for row in loaded] == [f"{kind}_load"] * 2
        nbits = 5 if kind == "hnsw" else 32
        counts = struct.pack("<3Q", DIM, POINTS, nbits)
        assert all(int(row["hash"]) == fnv1a(counts) for row in loaded)

    write_vecs(directory / "narrow.fvecs", [row[: DIM // 2] for row in centroids], "f")
    narrow = run(
        "build", "ivf", "--base", files["base.fvecs"], "--output", directory / "n.ivf",
        "--centroids", directory / "narrow.fvecs", "--cluster-ids", files["a.ivecs"],
        success=False,
    )  # fmt: skip
    assert narrow.returncode and "Centroid and base dimensions differ" in narrow.stderr

    # An opened counter must count at least once; -1 everywhere would hide a broken one.
    assert cycles["positive"] or not cycles["opened"]

    unknown = run("load", "ivf", "--index", ivf, "--repetitions", 2, success=False)
    assert unknown.returncode and "Unknown argument --repetitions" in unknown.stderr


def check_tie_aware(executable, directory):
    """Tie-aware recall over tripled points, with ties broken differently from the index."""
    generator = random.Random(7)

    def vector():
        # Rounded to float32 like the files, so Python distances match the driver's.
        return [
            struct.unpack("<f", struct.pack("<f", generator.uniform(-1, 1)))[0]
            for _ in range(DIM)
        ]

    distinct = [vector() for _ in range(300)]
    base = [point for point in distinct for _ in range(3)]  # IDs 3j, 3j+1, 3j+2 tie
    queries = [vector() for _ in range(10)]
    base_file, query_file = directory / "tie_base.fvecs", directory / "tie_query.fvecs"
    write_vecs(base_file, base, "f")
    write_vecs(query_file, queries, "f")

    def run(*args):
        return subprocess.run(
            [executable, *map(str, args)], capture_output=True, text=True, check=True
        ).stdout

    for metric in ("l2", "ip"):
        index, truth_file = directory / f"tie_{metric}.ivf", directory / "tie.ivecs"
        results = directory / "tie.csv"
        build = ("--clusters", 4, "--nbits", 32, "--metric", metric)
        run("build", "ivf", "--base", base_file, "--output", index, *build)

        def key(query, j):
            point = distinct[j]
            if metric == "l2":
                return squared_l2(query, point)
            return -sum(x * y for x, y in zip(query, point))

        def recalls(truth, nprobe):
            """Driver recalls and an independent recomputation from its results."""
            write_vecs(truth_file, truth, "i")
            stdout = run(
                "search", "ivf", "--index", index, "--queries", query_file,
                "--truth", truth_file, "--batch", 1, "--nprobe", nprobe, "--reps", 1,
                "--base", base_file, "--results", results,
            )  # fmt: skip
            lines = results.read_text().splitlines()
            for query, line in zip(queries, lines):
                # Raw vectors: each reported distance (squared L2, or 1 - dot) is this
                # query's distance to that ID.
                fields = line.split(",")
                for i, reported in zip(fields[1:11], fields[11:]):
                    exact = key(query, int(i) // 3) + (metric == "ip")
                    assert abs(float.fromhex(reported) - exact) <= 1e-4 * max(
                        1, abs(exact)
                    )
            found = [
                {int(i) for i in line.split(",")[1:11] if int(i) >= 0} for line in lines
            ]
            standard = tie_aware = 0.0
            for query, row, ids in zip(queries, truth, found):
                valid = [i for i in row if i >= 0]  # -1 pads the ground truth
                bound = key(query, valid[-1] // 3)
                close = sum(
                    key(query, i // 3) <= bound + 1e-6 * abs(bound) for i in ids
                )
                standard += len(ids & set(valid)) / len(valid) / len(queries)
                tie_aware += min(close, len(valid)) / len(valid) / len(queries)
            assert abs(comment(stdout, "recall_at_10") - standard) < 1e-9, metric
            assert abs(comment(stdout, "tie_aware_recall_at_10") - tie_aware) < 1e-9
            return found, standard, tie_aware

        nearest = [sorted(range(300), key=lambda j: key(q, j))[:4] for q in queries]
        # All copies of the three nearest points and one copy of the fourth.
        truth = [
            [3 * j + c for j in four[:3] for c in range(3)] + [3 * four[3]]
            for four in nearest
        ]
        found, _, _ = recalls(truth, 4)
        for row, four, ids in zip(truth, nearest, found):
            # Name a copy of the fourth point other than the one returned, if any was.
            copies = {3 * four[3] + c for c in range(3)}
            if copies & ids and copies - ids:
                row[9] = min(copies - ids)
        _, standard, tie_aware = recalls(truth, 4)
        assert tie_aware > standard, f"{metric}: no query broke the tie differently"
        _, _, tie_aware = recalls(truth, 1)
        assert tie_aware < 1, f"{metric}: one cluster should miss neighbors"
        # Five valid IDs end in a copy of the second point: six results are as close.
        _, standard, tie_aware = recalls([row[:5] + [-1] * 5 for row in truth], 4)
        assert abs(tie_aware - 1) < 1e-9, metric


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        check(sys.argv[1], Path(tmp))
        check_tie_aware(sys.argv[1], Path(tmp))
