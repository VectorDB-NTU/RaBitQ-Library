"""Benchmark protocol checks without external datasets or baseline packages."""

import importlib
import json
import shlex
import sys
from pathlib import Path

import numpy as np
import pytest

# Wheel tests may invoke pytest outside the checkout.
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
build_indexes = importlib.import_module("benchmarks.build_indexes")
query_index = importlib.import_module("benchmarks.query_index")
reproduce = importlib.import_module("benchmarks.reproduce")
compare = importlib.import_module("benchmarks.hotpaths.compare")


@pytest.fixture
def sweep(tmp_path, monkeypatch):
    queries = np.arange(12, dtype="float32").reshape(3, 4)
    truth = np.array([[0], [1], [2]], dtype="int32")
    record = {
        "config": {
            "base": build_indexes.DATASETS["gist1m"][0],
            "socket": 0,
            "method": "rabitq-ivf",
            "bits": 5,
            "k": 1,
            "base_count": 8,
            "query_count": 3,
            "index_dir": str(tmp_path),
        },
        "search": {"cpu_placement": {"allowed_cpus": [0]}},
    }
    initial = tmp_path / "initial.json"
    initial.write_text(json.dumps(record))
    output = tmp_path / "sweep.json"
    monkeypatch.setattr(
        query_index.os, "sched_getaffinity", lambda _: {0}, raising=False
    )
    monkeypatch.setattr(query_index, "query_set", lambda *_: (queries, truth))
    monkeypatch.setattr(query_index, "load_index", lambda *_: object())
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "query_index.py",
            str(initial),
            "--dataset",
            "gist1m",
            "--output",
            str(output),
        ],
    )
    return initial, output


def test_recall_uses_timed_single_query_results(sweep, monkeypatch):
    _, output = sweep
    calls = []

    def search(index, config, queries, threads):
        # Batch and single-query paths deliberately return different neighbors.
        calls.append((len(queries), threads))
        ids = (
            (queries[:, :1] / 4).astype("int32")
            if len(queries) == 1
            else np.full((len(queries), 1), 7)
        )
        return ids, np.zeros_like(ids, dtype="float32")

    monkeypatch.setattr(query_index, "search", search)
    query_index.main()
    record = json.loads(output.read_text())
    assert set(calls) == {(1, 1)}
    assert record["recall_mode"] == "one_query_per_call"
    assert len(record["query_points"]) == 10
    assert all(point["recall"] == 1 for point in record["query_points"])
    assert all(point["one_query_service_s"] > 0 for point in record["query_points"])


def test_sweep_rejects_wrong_query_count_before_search(sweep, monkeypatch):
    initial, output = sweep
    record = json.loads(initial.read_text())
    record["config"]["query_count"] = 4
    initial.write_text(json.dumps(record))
    monkeypatch.setattr(
        query_index, "load_index", lambda *_: pytest.fail("loaded index")
    )
    with pytest.raises(SystemExit) as error:
        query_index.main()
    assert error.value.code == 2
    assert not output.exists()


@pytest.mark.parametrize(
    "key,value",
    [("bits", 9), ("base_count", 980000), ("threads", 16), ("metric", "ip")],
)
def test_ann_record_rejects_wrong_settings(key, value):
    base, queries, truth, metric = build_indexes.DATASETS["gist1m"]
    cfg = dict(
        method="rabitq-ivf",
        metric=metric,
        base=str(ROOT / base),
        queries=str(ROOT / queries),
        groundtruth=str(ROOT / truth),
        base_count=1000000,
        query_count=1000,
        base_limit=None,
        query_limit=None,
        threads=48,
        socket=0,
        k=10,
        nlist=4096,
        opq=False,
        bits=5,
    )
    record = {"config": cfg, "data": {"dimension": 960}}
    build_indexes.validate_record(record, "gist1m", "rabitq-ivf-1p4")
    cfg[key] = value
    with pytest.raises(ValueError, match="unexpected ANN configuration"):
        build_indexes.validate_record(record, "gist1m", "rabitq-ivf-1p4")


@pytest.mark.parametrize("stage", ["all", "build", "query", "export"])
def test_partial_reproduction_selects_only_requested_work(monkeypatch, capsys, stage):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "reproduce.py",
            "--datasets",
            "dbpedia",
            "--methods",
            "faiss-pqfs",
            "--stage",
            stage,
            "--dry-run",
        ],
    )
    reproduce.main()
    commands = capsys.readouterr().out
    assert "gist1m" not in commands
    assert "run_kmeans.py" not in commands
    assert ("download_datasets.py" in commands) == (stage != "export")
    assert ("build_indexes.py" in commands) == (stage in ("all", "build"))
    assert ("run_sweeps.py" in commands) == (stage in ("all", "query"))
    assert ("plot_results.py" in commands) == (stage in ("all", "export"))


@pytest.mark.parametrize("dataset", ["gist1m", "dbpedia"])
def test_export_expects_turbovec_only_for_inner_product(
    tmp_path, monkeypatch, capsys, dataset
):
    argv = ["reproduce.py", "--stage", "export", "--benchmarks", "flat"]
    argv += ["--datasets", dataset, "--output-dir", str(tmp_path)]
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(reproduce.subprocess, "run", lambda *_, **__: None)
    if dataset == "dbpedia":
        with pytest.raises(SystemExit):
            reproduce.main()
        assert "dbpedia/turbovec-4.json" in capsys.readouterr().err
    else:
        reproduce.main()


def test_recall_rejects_missing_query_results():
    from benchmarks.run import recall_at_k

    with pytest.raises(ValueError, match="shapes differ"):
        recall_at_k(np.array([[0]]), np.array([[0], [1]]))


def test_kmeans_export_rejects_wrong_metric_before_writing(tmp_path):
    from benchmarks.run_kmeans import publish

    docs = tmp_path / "docs"
    docs.mkdir()
    page = docs / "kmeans.md"
    page.write_text("original content")
    results = tmp_path / "results/gist1m"
    results.mkdir(parents=True)
    record = {
        "config": {
            "dataset": "gist1m",
            "method": "faiss",
            "metric": "ip",
            "seed": 42,
            "socket": 0,
            "k": 4096,
            "threads": 48,
            "niter": 25,
            "nq": 1000,
            "n": 1000000,
            "d": 960,
        },
        "quality": {"nprobe": 40},
    }
    (results / "faiss.json").write_text(json.dumps(record))
    with pytest.raises(ValueError, match="unexpected benchmark configuration"):
        publish(tmp_path / "results", docs, datasets=["gist1m"], methods=["faiss"])
    assert page.read_text() == "original content"


def test_kmeans_export_uses_the_qgemeans_iteration_limit(tmp_path):
    from benchmarks.run_kmeans import publish

    docs = tmp_path / "docs"
    (docs / "figures").mkdir(parents=True)
    page = docs / "kmeans.md"
    page.write_text(
        "".join(
            f"<!-- kmeans:{name}:start -->\n<!-- kmeans:{name}:end -->\n"
            for name in ("gist1m", "dbpedia")
        )
    )
    retained = "gist1m,faiss,4096,48,25,25,84.1,81.0,3.1,1034624.8,0.8157,40\n"
    csv_path = docs / "figures/kmeans.csv"
    csv_path.write_text(
        "dataset,method,clusters,threads,iteration_limit,actual_iterations,"
        "total_s,training_s,assignment_s,wcss,recall_at_10,nprobe\n" + retained
    )
    results = tmp_path / "results/gist1m"
    results.mkdir(parents=True)
    record = {
        "config": {
            "dataset": "gist1m",
            "method": "qgemeans",
            "metric": "l2",
            "seed": 42,
            "socket": 0,
            "k": 4096,
            "threads": 48,
            "niter": 8,
            "nq": 1000,
            "n": 1000000,
            "d": 960,
        },
        "timing": {
            "total_s": 12.5,
            "training_s": None,
            "assignment_s": None,
            "actual_iterations": 8,
        },
        "quality": {"nprobe": 40, "wcss": 1.0e6, "recall_at_10": 0.8},
    }
    (results / "qgemeans.json").write_text(json.dumps(record))
    publish(tmp_path / "results", docs, datasets=["gist1m"], methods=["qgemeans"])
    rows = csv_path.read_text().splitlines(keepends=True)
    assert rows[1] == retained
    assert rows[2] == "gist1m,qgemeans,4096,48,8,8,12.5,,,1000000.0,0.8,40\n"
    assert "| QGEMeans | 12.50 | 1000000 | 0.800000 | 8 |" in page.read_text()

    record["config"]["niter"] = 25
    (results / "qgemeans.json").write_text(json.dumps(record))
    with pytest.raises(ValueError, match="unexpected benchmark configuration"):
        publish(tmp_path / "results", docs, datasets=["gist1m"], methods=["qgemeans"])


def _write_sweep(directory, name, cpu):
    (directory / "gist1m").mkdir(parents=True, exist_ok=True)
    (directory / "sweeps" / "gist1m").mkdir(parents=True, exist_ok=True)
    record = {
        "config": {"query_count": 10},
        "build": {"cpu_placement": {"allowed_cpus": [0]}},
        "hardware": {"cpu": cpu},
    }
    (directory / "gist1m" / f"{name}.json").write_text(json.dumps(record))
    sweep = {
        "status": "single_query_set",
        "dataset": "gist1m",
        "query_count": 10,
        "query_points": [
            {"setting": {"nprobe": 1}, "recall": 0.9, "one_query_service_s": 0.01}
        ],
        "thread_environment": dict.fromkeys(
            ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"), "1"
        ),
        "cpu_affinity": [0],
    }
    (directory / "sweeps" / "gist1m" / f"{name}.json").write_text(json.dumps(sweep))


@pytest.mark.parametrize("cpus", [("CPU A", "CPU A"), ("CPU A", "CPU B")])
def test_plot_subtitle_uses_the_recorded_cpu(tmp_path, monkeypatch, cpus):
    monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path))
    pytest.importorskip("matplotlib")
    plot_results = importlib.import_module("benchmarks.plot_results")
    monkeypatch.setattr(plot_results, "validate_record", lambda *_: None)
    monkeypatch.setattr(plot_results, "settings", lambda _: [{"nprobe": 1}])
    methods = ("rabitq-ivf-1p4", "faiss-rabitqfs-1p4")
    for name, cpu in zip(methods, cpus):
        _write_sweep(tmp_path / "in", name, cpu)
    output = tmp_path / "out"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "plot_results.py",
            "--input-dir",
            str(tmp_path / "in"),
            "--output-dir",
            str(output),
            "--datasets",
            "gist1m",
            "--methods",
            *methods,
        ],
    )
    if cpus[0] != cpus[1]:
        with pytest.raises(ValueError, match="selected records span CPUs"):
            plot_results.main()
        assert not (output / "ivf-gist1m-qps-recall.svg").exists()
        return
    plot_results.main()
    assert "CPU: CPU A" in (output / "ivf-gist1m-qps-recall.svg").read_text()


# Prints driver-style CSV and a results file: query, two IDs, two hexadecimal distances.
# The hash argument gives one hash per repetition, separated by ":".
FAKE_DRIVER = """
import sys
ns, digests, ids, distances, prefix = sys.argv[1:6]
digests = digests.split(":") * 2
print("# fake driver")
print("operation,repetition,operations,seconds,ns_per_operation,hash,calls,"
      "call_p50_ns,call_p99_ns,call_max_ns,user_cycles")
for rep in range(2):
    print(f"op,{rep},10,1e-6,{ns},{digests[rep]},10,{ns},{float(ns) * 2},{float(ns) * 3},300")
with open(prefix + ".results", "w") as output:
    output.write(f"0,{ids},{distances}\\n")
"""


def _run_compare(tmp_path, monkeypatch, before, after=None, *extra):
    script = tmp_path / "fake_driver.py"
    script.write_text(FAKE_DRIVER)

    def command(ns, digest, ids, distances):
        return shlex.join(
            [sys.executable, str(script), ns, digest, ids, distances, "{output}"]
        )

    argv = ["compare.py", "--before", command(*before), "--pairs", "3"]
    if after:
        argv += ["--after", command(*after)]
    output = tmp_path / "evidence"
    argv += ["--output", str(output), "--notes", "test", *extra]
    monkeypatch.setattr(sys, "argv", argv)
    status = compare.main()
    return status, json.loads((output / "results.json").read_text())


ONE_TWO = "0x1p+0,0x1p+1"


@pytest.mark.parametrize(
    ("after_distances", "compatible"),
    [(ONE_TWO, [0]), ("0x1p+0,0x1.8p+1", [])],
)
def test_compare_records_mismatches_and_keeps_timing(
    tmp_path, monkeypatch, after_distances, compatible
):
    # The second ID differs at the k-th (last) distance, where a tie is possible.
    status, report = _run_compare(
        tmp_path,
        monkeypatch,
        ("100", "1", "4,5", ONE_TWO),
        ("110", "2", "4,6", after_distances),
    )
    assert status == 4 and report["status"] == "mismatch"
    assert [m["pair"] for m in report["mismatches"]] == [0, 1, 2]
    first = report["mismatches"][0]
    assert first["first_row"] == {
        "before": ["op", "0", "10", "1"],
        "after": ["op", "0", "10", "2"],
    }
    results = first["results"]
    assert results["differing_queries"] == [0]
    assert results["tie_compatible_queries"] == compatible
    assert results["first"]["before_ids"] == ["4", "5"]
    assert results["first"]["after_ids"] == ["4", "6"]
    assert results["first"]["tie_compatible"] is bool(compatible)
    assert (results["first_incompatible"] is None) is bool(compatible)
    assert report["summary"]["op"]["valid_pairs"] == 3
    assert report["summary"]["op"]["ratio_median"] == pytest.approx(1.1)


def test_compare_finds_a_mismatch_in_a_later_repetition(tmp_path, monkeypatch):
    status, report = _run_compare(
        tmp_path,
        monkeypatch,
        ("100", "1:1", "4,5", ONE_TWO),
        ("100", "1:2", "4,5", ONE_TWO),
    )
    assert status == 4
    first = report["mismatches"][0]
    assert first["first_row"]["after"] == ["op", "1", "10", "2"]
    assert first["results"] is None  # identical result files


T1, T2, T4 = "0x1p+0", "0x1p+1", "0x1p+2"


@pytest.mark.parametrize(
    ("distances", "before", "after", "expected"),
    [
        ((T1, T2, T4), ("4", "5", "6"), ("5", "4", "6"), False),  # swapped, no tie
        ((T1, T2, T4), ("4", "5", "6"), ("4", "9", "6"), False),  # wrong ID
        ((T1, T2, T4), ("4", "5", "6"), ("4", "5", "9"), True),  # tie at the k-th
        ((T1, T1, T4), ("4", "5", "6"), ("5", "4", "6"), True),  # reordered tie
        ((T1, T1, T4), ("4", "5", "6"), ("4", "9", "6"), False),  # wrong tied ID
        ((T1, T4, T4), ("4", "5", "6"), ("4", "6", "9"), True),  # k-th group
        ((T1, T2, T4), ("4", "5", "6"), ("4", "5", "4"), False),  # repeated ID
        ((T1, T4, T4), ("4", "5", "5"), ("4", "5", "6"), False),  # repeated before
        ((T4, T2, T4), ("4", "5", "6"), ("9", "5", "6"), False),  # unsorted
        ((T1, T4, "inf"), ("4", "5", "-1"), ("4", "5", "7"), False),  # ID at +inf
        ((T1, "inf", "inf"), ("4", "-1", "-1"), ("4", "-1", "-1"), True),  # padding
        ((T1, T2, T2), ("4", "-1", "6"), ("4", "-1", "6"), False),  # -1 not at +inf
    ],
)
def test_tie_compatible_groups_ids_by_distance(distances, before, after, expected):
    assert compare.tie_compatible(before, distances, after, distances) is expected


def test_tie_compatible_requires_identical_distances():
    assert not compare.tie_compatible(("4", "5"), (T1, T2), ("4", "5"), (T1, T4))
    assert not compare.tie_compatible(("4", "5"), (T1, T4), ("4", "5"), (T2, T4))


def test_compare_lists_every_differing_query(tmp_path):
    before, after = tmp_path / "before", tmp_path / "after"
    lines = [
        ("0,4,5,6", "0,4,5,6"),
        ("1,4,5,6", "1,4,5,9"),  # tie at the k-th distance
        ("2,4,5,6", "2,5,4,6"),  # swapped
        ("3,4,5,6", "3,4,5,8"),
        ("4,4,5,6", "5,4,5,6"),  # rows of different queries
    ]
    tail = f",{T1},{T2},{T4}\n"
    before.write_text("".join(b + tail for b, _ in lines))
    after.write_text("".join(a + tail for _, a in lines))
    result = compare.first_difference(before, after)
    assert result["differing_queries"] == [1, 2, 3, 4]
    assert result["tie_compatible_queries"] == [1, 3]
    assert result["first"]["query"] == 1
    assert result["first_incompatible"]["query"] == 2
    assert result["first_incompatible"]["after_distances"] == [1.0, 2.0, 4.0]


def test_compare_reports_result_files_of_different_lengths(tmp_path):
    before, after = tmp_path / "before", tmp_path / "after"
    before.write_text("0,4,0x1p+0\n1,5,0x1p+0\n")
    after.write_text("0,4,0x1p+0\n")
    assert compare.first_difference(before, after) == {
        "differing_queries": [],
        "tie_compatible_queries": [],
        "row_counts": [2, 1],
        "first": None,
        "first_incompatible": None,
    }
    assert compare.first_difference(before, before) is None
    assert compare.first_difference(before, tmp_path / "missing") is None


def test_compare_aa_mode_reruns_the_before_command(tmp_path, monkeypatch):
    status, report = _run_compare(tmp_path, monkeypatch, ("100", "1", "4,5", ONE_TWO))
    assert status == 0 and report["status"] == "passed"
    assert report["mode"] == "aa"
    assert report["commands"]["before"] == report["commands"]["after"]
    assert report["executables"]["before"]["sha256"]
    assert report["summary"]["op"]["ratio_median"] == 1
    assert report["runs"][0]["metadata"] == ["fake driver"]


def test_compare_keeps_but_excludes_invalid_runs(tmp_path, monkeypatch):
    status, report = _run_compare(
        tmp_path,
        monkeypatch,
        ("100", "1", "4,5", ONE_TWO),
        None,
        "--max-load",
        "-1",
    )
    assert status == 3 and report["status"] == "insufficient"
    assert report["insufficient"] == {"op": 0}
    assert len(report["runs"]) == 6
    assert not any(run["valid"] for run in report["runs"])
    assert "load average" in report["runs"][0]["invalid_reasons"][0]
    assert report["summary"] == {}
    assert report["medians_ns"] == {"before": {}, "after": {}}
    assert (tmp_path / "evidence" / "pair-2-after.csv").exists()


def test_compare_mismatch_outranks_insufficient_pairs(tmp_path, monkeypatch):
    status, report = _run_compare(
        tmp_path,
        monkeypatch,
        ("100", "1", "4,5", ONE_TWO),
        ("110", "2", "4,6", ONE_TWO),
        "--max-load",
        "-1",
    )
    assert status == 4 and report["status"] == "mismatch"
    assert report["insufficient"] == {"op": 0}


def test_cpu_times_counts_idle_and_iowait_as_idle():
    stat = (
        "cpu  1 2 3 4 5 6 7 8 9 10\n"
        "cpu5 10 1 20 1000 50 3 2 4 5 6\n"
        "cpu6 1 1 1 1 1 1 1 1 0 0\n"
    )
    # user nice system irq softirq steal are busy; idle and iowait are not. Guest
    # time is already part of user time.
    assert compare.cpu_times({5}, stat) == {5: (40, 1090)}
    real = compare.cpu_times({0})
    assert 0 <= real[0][0] <= real[0][1]


def test_busy_reasons_rejects_unsampled_cpus():
    fractions, reasons = compare.busy_reasons(
        [5, 6], {5: (0, 100), 6: (0, 100)}, {5: (30, 200), 6: (0, 100)}, "before", 0.1
    )
    assert fractions == {5: 0.3}
    assert reasons == [
        "cpu 5 30% busy before the run",
        "cpu 6 not sampled before the run",
    ]


def test_compare_rejects_cpus_missing_from_proc_stat(tmp_path, monkeypatch):
    with pytest.raises(SystemExit) as error:
        _run_compare(
            tmp_path,
            monkeypatch,
            ("100", "1", "4,5", ONE_TWO),
            None,
            "--pinned-cpus",
            "99999",
        )
    assert error.value.code == 2
    assert not (tmp_path / "evidence").exists()


def test_compare_checks_pinned_and_sibling_cpus_around_each_run(tmp_path, monkeypatch):
    state = {5: [0, 10000], 53: [0, 10000]}  # busy and total jiffies since boot
    calls = []
    # Call 0 checks the CPUs exist. Each run then samples before and after the idle
    # window (pinned and siblings) and around the command (siblings only).
    busy = {(2, 5): 60, (8, 53): 50}

    def fake_cpu_times(cpus, stat=None):
        calls.append(sorted(cpus))
        for cpu in cpus:
            state[cpu][0] += busy.get((len(calls) - 1, cpu), 0)
            state[cpu][1] += 100
        return {cpu: tuple(state[cpu]) for cpu in cpus}

    sleeps = []
    monkeypatch.setattr(compare, "cpu_times", fake_cpu_times)
    monkeypatch.setattr(compare.time, "sleep", sleeps.append)
    status, report = _run_compare(
        tmp_path,
        monkeypatch,
        ("100", "1", "4,5", ONE_TWO),
        ("90", "1", "4,5", ONE_TWO),
        "--pinned-cpus",
        "5",
        "--sibling-cpus",
        "53",
        "--max-busy",
        "0.3",
        "--idle-window",
        "0.25",
    )
    assert calls[:5] == [[5, 53], [5, 53], [5, 53], [53], [53]]
    assert len(calls) == 25 and sleeps == [0.25] * 6
    assert report["validity"]["idle_window"] == 0.25
    runs = report["runs"]
    assert [(r["pair"], r["version"]) for r in runs[:4]] == [
        (0, "before"),
        (0, "after"),
        (1, "after"),
        (1, "before"),
    ]
    assert runs[0]["invalid_reasons"] == ["cpu 5 60% busy before the run"]
    assert runs[0]["idle_busy"] == {"5": 0.6, "53": 0.0}
    assert runs[1]["invalid_reasons"] == ["cpu 53 50% busy during the run"]
    assert all(r["valid"] for r in runs[2:])
    assert status == 3 and report["insufficient"] == {"op": 2}
    assert [p["pair"] for p in report["summary"]["op"]["pairs"]] == [1, 2]
    assert report["medians_ns"] == {"before": {"op": 100.0}, "after": {"op": 90.0}}


def test_compare_summary_pairs_ratios_cycles_and_tails():
    def rows(ns, cycles, p99, maximum):
        cycles = cycles if isinstance(cycles, list) else [cycles] * len(ns)
        return {
            "op": [
                {
                    "operations": "10",
                    "ns_per_operation": str(value),
                    "call_p50_ns": str(value),
                    "call_p99_ns": str(p99),
                    "call_max_ns": str(maximum),
                    "user_cycles": str(count),
                }
                for value, count in zip(ns, cycles)
            ]
        }

    # Per pair, before and after: ns and user cycles per repetition, p99 and max.
    # Wall ratios 0.9, 1.0, 1.2, 1.05, 1.3; cycle ratios 1.2, 1.0, 1.5, none, 0.8.
    pairs = [
        (([100, 100, 130], 1000, 150, 900), ([90, 90, 95], 1200, 160, 240)),
        (([100, 100, 100], 1000, 151, 200), ([100, 100, 100], 1000, 140, 195)),
        (([100, 100, 100], 1000, 152, 200), ([120, 120, 120], 1500, 170, 230)),
        (([100, 100, 100], 1000, 153, 200), ([105] * 3, [1300, -1, 1300], 180, 250)),
        (([100, 100, 100], 1000, 154, 200), ([130, 130, 130], 800, 190, 260)),
        (([100], 1, 1, 1), ([500], 1, 1, 9999)),  # invalid pair
    ]
    samples, runs = {}, []
    for pair, (before, after) in enumerate(pairs):
        samples[(pair, "before")] = rows(*before)
        samples[(pair, "after")] = rows(*after)
        runs += [
            # The last pair has one invalid side only, which excludes it too.
            {
                "pair": pair,
                "version": v,
                "returncode": 0,
                "valid": pair != 5 or v == "before",
            }
            for v in ("before", "after")
        ]
    summary = compare.summarize(runs, samples)["op"]
    assert summary["valid_pairs"] == 5
    ratios = [p["ratio"] for p in summary["pairs"]]
    assert ratios == pytest.approx([0.9, 1.0, 1.2, 1.05, 1.3])
    assert summary["ratio_median"] == pytest.approx(1.05)
    assert summary["ratio_min"] == pytest.approx(0.9)
    assert summary["ratio_max"] == pytest.approx(1.3)
    assert summary["after_slower_pairs"] == 3
    assert summary["pairs"][0]["before_cycles"] == 100  # per query
    assert summary["pairs"][3]["after_cycles"] is None  # one repetition multiplexed
    assert "cycles_ratio" not in summary["pairs"][3]
    assert summary["cycles_pairs"] == 4
    assert summary["cycles_ratio_median"] == pytest.approx(1.1)
    assert summary["cycles_after_higher_pairs"] == 2
    assert summary["pairs"][0]["before_call_p50_ns"] == 100  # median, not max
    assert summary["after_call_p50_ns"] == pytest.approx(105)
    assert summary["before_call_p99_ns"] == pytest.approx(152)
    assert summary["after_call_p99_ns"] == pytest.approx(170)
    assert summary["before_call_max_ns"] == 900
    assert summary["after_call_max_ns"] == 260


def test_compare_parses_cpu_lists():
    assert compare.parse_cpus("6-9,20") == [6, 7, 8, 9, 20]
    assert compare.parse_cpus("") == []
