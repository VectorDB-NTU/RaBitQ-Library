"""File-based C++ clustering examples interoperate with C++ index builders."""

import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

BIN = Path(__file__).resolve().parents[2] / "bin"


def run_cpp(name, *args):
    executable = BIN / (name + (".exe" if os.name == "nt" else ""))
    if not executable.is_file():
        message = f"Build the C++ example target {name} first"
        if os.environ.get("RABITQ_REQUIRE_CPP_EXAMPLES") == "1":
            pytest.fail(message)
        pytest.skip(message)
    return subprocess.run(
        [str(executable), *map(str, args)],
        env=dict(os.environ, OMP_THREAD_LIMIT="2", OMP_NUM_THREADS="2"),
        capture_output=True,
        text=True,
        timeout=60,
    )


def read_vecs(path, rows, cols, dtype):
    words = np.fromfile(path, dtype=np.uint32).reshape(rows, cols + 1)
    np.testing.assert_array_equal(words[:, 0], cols)
    return words[:, 1:].copy().view(dtype)


@pytest.mark.parametrize("method,k", [("qgkmeans", 33), ("rabitqkmeans", 16)])
@pytest.mark.parametrize("index_metric", ["l2", "ip", "cosine"])
def test_cpp_clustering_file_outputs(tmp_path, method, k, index_metric):
    # The clustering examples take l2 or ip; unit vectors cluster alike for cosine.
    metric = "l2" if index_metric == "l2" else "ip"
    data = np.random.default_rng(42).standard_normal((512, 65)).astype(np.float32)
    if metric == "ip":
        data /= np.linalg.norm(data, axis=1, keepdims=True)
    words = np.empty((len(data), data.shape[1] + 1), dtype=np.uint32)
    words[:, 0] = data.shape[1]
    words[:, 1:] = data.view(np.uint32)
    source = tmp_path / "data.fvecs"
    words.tofile(source)
    centroids_path = tmp_path / "centroids.fvecs"
    labels_path = tmp_path / "labels.ivecs"
    result = run_cpp(
        method,
        source,
        k,
        centroids_path,
        labels_path,
        *([metric] if metric == "ip" else []),
    )
    assert result.returncode == 0, result.stdout + result.stderr
    centroids = read_vecs(centroids_path, k, data.shape[1], np.float32)
    labels = read_vecs(labels_path, len(data), 1, np.uint32).ravel()
    assert np.isfinite(centroids).all()
    original, centers = data.astype(np.float64), centroids.astype(np.float64)
    if metric == "ip":
        np.testing.assert_allclose(np.linalg.norm(centers, axis=1), 1.0, atol=1e-6)
        distances = 1 - original @ centers.T
    else:
        distances = np.sum((original[:, None, :] - centers) ** 2, axis=2)
    np.testing.assert_array_equal(labels, distances.argmin(axis=1))
    np.testing.assert_array_equal(np.fromfile(source, dtype=np.uint32), words.ravel())

    index_path = tmp_path / "index.bin"
    if method == "qgkmeans":
        result = run_cpp(
            "ivf_rabitq_indexing",
            source,
            centroids_path,
            labels_path,
            3,
            index_path,
            index_metric,
        )
    else:
        result = run_cpp(
            "hnsw_rabitq_indexing",
            source,
            centroids_path,
            labels_path,
            16,
            32,
            5,
            index_path,
            index_metric,
        )
    assert result.returncode == 0, result.stdout + result.stderr
    result = run_cpp(
        "cpp_example_index_check",
        "ivf" if method == "qgkmeans" else "hnsw",
        index_path,
        source,
        index_metric,
        3 if method == "qgkmeans" else 5,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize(
    "example,args",
    [
        ("ivf_rabitq_indexing", ["data.fvecs", "c.fvecs", "ids.ivecs", 3, "index"]),
        (
            "hnsw_rabitq_indexing",
            ["data.fvecs", "c.fvecs", "ids.ivecs", 16, 32, 5, "index"],
        ),
        ("symqg_indexing", ["data.fvecs", 32, 64, "index"]),
    ],
)
def test_cpp_indexing_examples_reject_unknown_metric(tmp_path, example, args):
    args = [tmp_path / arg if isinstance(arg, str) else arg for arg in args]
    result = run_cpp(example, *args, "dot")
    assert result.returncode == 1
    assert "Metric type must be l2, ip or cosine" in result.stderr
    assert not (tmp_path / "index").exists()


@pytest.mark.parametrize(
    "options,message",
    [
        (["dot"], "Metric type must be l2 or ip"),
        (["l2", "ivf"], "Routing must be flat, hnsw or irq"),
    ],
)
def test_cpp_ivf_ssd_indexing_rejects_invalid_arguments(tmp_path, options, message):
    index = tmp_path / "index"
    result = run_cpp("ivf_ssd_indexing", tmp_path / "data.fvecs", 4, 9, index, *options)
    assert result.returncode == 1
    assert message in result.stderr
    assert not index.exists()
    assert not Path(f"{index}.ssd").exists()


def test_cpp_ivf_ssd_querying_rejects_unknown_routing(tmp_path):
    files = [tmp_path / name for name in ("index", "query.fvecs", "truth.ivecs")]
    result = run_cpp("ivf_ssd_querying", *files, "ivf")
    assert result.returncode == 1
    assert "Routing must be flat, hnsw or irq" in result.stderr


@pytest.mark.parametrize("method", ["qgkmeans", "rabitqkmeans"])
def test_cpp_clustering_synthetic_demo(method):
    result = run_cpp(method)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "final assignment count=" in result.stdout


@pytest.mark.parametrize("method", ["qgkmeans", "rabitqkmeans"])
@pytest.mark.parametrize("count", ["0", "-1", "16x", "184467440737095516160"])
def test_cpp_clustering_rejects_invalid_count(tmp_path, method, count):
    result = run_cpp(method, "unused.fvecs", count, tmp_path / "c", tmp_path / "ids")
    assert result.returncode == 1
    assert "num_clusters must be a positive integer" in result.stderr
    assert not (tmp_path / "c").exists()
    assert not (tmp_path / "ids").exists()


@pytest.mark.parametrize("method", ["qgkmeans", "rabitqkmeans"])
def test_cpp_clustering_usage_and_errors(tmp_path, method):
    result = run_cpp(method, "unused.fvecs")
    assert result.returncode == 1
    assert "Usage:" in result.stderr
    args = [tmp_path / "missing.fvecs", 33, tmp_path / "c", tmp_path / "ids"]
    result = run_cpp(method, *args, "cosine")
    assert result.returncode == 1
    assert "metric must be l2 or ip" in result.stderr
    result = run_cpp(method, *args)
    assert result.returncode == 1
    assert "File does not exist:" in result.stderr


@pytest.mark.parametrize("required", [False, True])
def test_missing_cpp_example_fails_when_required(tmp_path, monkeypatch, required):
    monkeypatch.setitem(run_cpp.__globals__, "BIN", tmp_path)
    monkeypatch.setenv("RABITQ_REQUIRE_CPP_EXAMPLES", "1" if required else "0")
    expected = pytest.fail.Exception if required else pytest.skip.Exception
    with pytest.raises(
        expected, match=r"Build the C\+\+ example target qgkmeans first"
    ):
        run_cpp("qgkmeans")
