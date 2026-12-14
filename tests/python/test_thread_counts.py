"""Thread requests are safe and preserve search results across all indexes."""

import os
import subprocess
import sys

import numpy as np
import pytest
from rabitqlib import HnswIndex, IvfIndex, SymqgIndex

MAX_THREADS = int(np.iinfo(np.uintp).max)


@pytest.mark.parametrize("kind", ["ivf", "hnsw", "qg"])
@pytest.mark.parametrize("metric", ["l2", "ip"])
@pytest.mark.parametrize("build_threads", [0, 1, MAX_THREADS])
def test_build_and_search_thread_counts(kind, metric, build_threads):
    rng = np.random.default_rng(431)
    data = rng.standard_normal((96, 64)).astype(np.float32)
    data /= np.linalg.norm(data, axis=1, keepdims=True)
    if kind == "ivf":
        index = IvfIndex(64, 1, nbits=8, metric=metric)
        search_args = {"nprobe": 1}
    elif kind == "hnsw":
        index = HnswIndex(
            64, num_clusters=1, M=16, ef_construction=96, nbits=8, metric=metric
        )
        search_args = {"ef_search": 96}
    else:
        index = SymqgIndex(64, max_degree=32, ef_construction=96, metric=metric)
        search_args = {"ef_search": 96}
    if kind == "qg":
        index.add(data, num_threads=build_threads)
    else:
        index.set_centroids(data.mean(axis=0, keepdims=True))
        index.add(
            data,
            cluster_ids=np.zeros(len(data), dtype=np.uint32),
            num_threads=build_threads,
        )

    # Compare searches on the same graph; parallel construction may change its topology.
    expected_ids, expected_distances = index.search(
        data, k=5, num_threads=1, **search_args
    )
    self_recall = np.mean(expected_ids[:, 0] == np.arange(len(data)))
    if kind == "ivf":
        assert self_recall == 1
    else:
        # A parallel or unseeded graph build can leave a point unreachable (#216).
        assert self_recall >= 0.95
    assert np.isfinite(expected_distances).all()
    for threads in (0, MAX_THREADS):
        ids, distances = index.search(data, k=5, num_threads=threads, **search_args)
        np.testing.assert_array_equal(ids, expected_ids)
        np.testing.assert_array_equal(distances, expected_distances)
        # A small or empty query batch must remain valid with an oversized request.
        for count in (0, 1):
            ids, distances = index.search(
                data[:count], k=5, num_threads=threads, **search_args
            )
            np.testing.assert_array_equal(ids, expected_ids[:count])
            np.testing.assert_array_equal(distances, expected_distances[:count])


@pytest.mark.parametrize("limit", ["1", "2"])
def test_automatic_thread_count_respects_omp_num_threads(limit):
    # txtai sets OMP_NUM_THREADS=1 on macOS so coexisting OpenMP runtimes (Faiss,
    # PyTorch) stay single-threaded; a default add must not start a worker team.
    code = """
import sys
from rabitqlib._rabitqlib import _available_cpu_count, _default_thread_count
expected = min(int(sys.argv[1]), _available_cpu_count())
assert _default_thread_count() == expected, (_default_thread_count(), expected)
"""
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = limit
    result = subprocess.run(
        [sys.executable, "-c", code, limit],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_default_set_centroids_respects_omp_num_threads(tmp_path):
    # IVF set_centroids used to build HNSW routing with every CPU, whatever the
    # OpenMP limit. With one OpenMP thread, two default builds must agree.
    code = """
import sys
from pathlib import Path
import numpy as np
from rabitqlib import IvfIndex
data = np.random.default_rng(42).standard_normal((1024, 64)).astype(np.float32)
saved = []
for run in range(2):
    index = IvfIndex(64, 1024, nbits=1, routing="hnsw", seed=7)
    index.set_centroids(data)
    index.add(data[:1], cluster_ids=[0], num_threads=1)
    path = Path(sys.argv[1]) / f"run-{run}.index"
    index.save(str(path))
    sidecar = Path(str(path) + ".hnsw")
    saved.append(path.read_bytes() + (sidecar.read_bytes() if sidecar.exists() else b""))
assert saved[0] == saved[1]
"""
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    result = subprocess.run(
        [sys.executable, "-c", code, str(tmp_path)],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def symqg_add_thread_growth(add_args):
    """Threads a SymqgIndex.add with OMP_NUM_THREADS=1 leaves behind, on Linux."""
    code = f"""
import os
import numpy as np
from rabitqlib import SymqgIndex
data = np.random.default_rng(42).standard_normal((256, 64)).astype(np.float32)
before = len(os.listdir("/proc/self/task"))
SymqgIndex(64, max_degree=32, ef_construction=64, seed=1).add(data{add_args})
print(len(os.listdir("/proc/self/task")) - before)
"""
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    result = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return int(result.stdout.split()[-1])


@pytest.mark.skipif(
    not sys.platform.startswith("linux") or len(os.sched_getaffinity(0)) < 2,
    reason="counts threads in /proc and needs at least two CPUs",
)
def test_default_symqg_add_respects_omp_num_threads():
    # SymqgIndex.add resolves no thread count to 0, which OMP_NUM_THREADS caps, and
    # not to the graph builder's own default, which uses every CPU. Its graph does
    # not depend on the thread count, so count the threads the build starts instead.
    assert symqg_add_thread_growth("") == 0
    # The probe sees the worker an explicit second thread starts.
    assert symqg_add_thread_growth(", num_threads=2") > 0
