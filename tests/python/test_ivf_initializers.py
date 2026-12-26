"""Explicit centroid routing, persistence, and legacy initializer inference."""

import struct
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import format2_file
import numpy as np
import pytest
from rabitqlib import IvfIndex


@pytest.mark.parametrize("metric", ["l2", "ip"])
@pytest.mark.parametrize("threads", [1, 4, 8])
def test_hnsw_parallel_build_routes_and_reloads(tmp_path, metric, threads):
    count, dim = 1024, 65
    data = np.random.default_rng(42).standard_normal((count, dim)).astype(np.float32)
    data /= np.linalg.norm(data, axis=1, keepdims=True)
    index = IvfIndex(dim, count, nbits=4, metric=metric, routing="hnsw")
    index.set_centroids(data, num_threads=threads)
    index.add(data, cluster_ids=np.arange(count, dtype=np.uint32), num_threads=threads)
    # A parallel build may leave a centroid unreachable in the routing graph, so
    # check the aggregate self-recall of every point (one point per cluster).
    every, _ = index.search(data, 1, 8, num_threads=threads)
    assert np.count_nonzero(every[:, 0] == np.arange(count)) >= 0.99 * count
    labels = np.array([0, 17, 511, 1023], dtype=np.uint32)
    queries = data[labels]
    expected = index.search(queries, 1, 8, num_threads=threads)
    assert np.isfinite(expected[1]).all()
    path = tmp_path / "parallel-build.index"
    index.save(str(path))
    loaded = IvfIndex.load(str(path))
    for actual, reference in zip(
        loaded.search(queries, 1, 8, num_threads=threads), expected
    ):
        np.testing.assert_array_equal(actual, reference)


@pytest.mark.parametrize("metric", ["l2", "ip"])
def test_single_thread_set_centroids_builds_reproducible_hnsw_routing(tmp_path, metric):
    count, dim = 1024, 64
    data = np.random.default_rng(42).standard_normal((count, dim)).astype(np.float32)
    saved = []
    for run in range(2):
        index = IvfIndex(dim, count, nbits=1, metric=metric, routing="hnsw", seed=7)
        index.set_centroids(data, num_threads=1)
        index.add(data, cluster_ids=np.arange(count, dtype=np.uint32), num_threads=4)
        path = tmp_path / f"run-{run}.index"
        index.save(str(path))
        sidecar = Path(str(path) + ".hnsw")  # absent once the file embeds routing
        saved.append(
            path.read_bytes() + (sidecar.read_bytes() if sidecar.exists() else b"")
        )
    assert saved[0] == saved[1]


@pytest.mark.parametrize("metric", ["l2", "ip"])
def test_hnsw_concurrent_routing_windows_match_serial(tmp_path, metric):
    count, dim = 1024, 64
    rng = np.random.default_rng(42)
    data = rng.standard_normal((count, dim)).astype(np.float32)
    queries = rng.standard_normal((4, dim)).astype(np.float32)
    index = IvfIndex(dim, count, nbits=1, metric=metric, routing="hnsw")
    index.set_centroids(data)
    index.add(data, cluster_ids=np.arange(count, dtype=np.uint32), num_threads=1)
    probes = (1, 16, 400, 500)
    expected = [index.search(queries, 5, probe, num_threads=1) for probe in probes]
    path = tmp_path / "concurrent.index"
    index.save(str(path))
    for current in (index, IvfIndex.load(str(path))):
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = [
                pool.submit(current.search, queries, 5, probes[i % 4], num_threads=2)
                for i in range(12)
            ]
            for i, future in enumerate(futures):
                for actual, reference in zip(future.result(), expected[i % 4]):
                    np.testing.assert_array_equal(actual, reference)


@pytest.mark.parametrize("metric", ["l2", "ip"])
def test_hnsw_add_assigns_points_to_their_nearest_centroids(tmp_path, metric):
    clusters, dim, num_points = 1024, 65, 256
    rng = np.random.default_rng(42)
    centroids = rng.standard_normal((clusters, dim)).astype(np.float32)
    # Each point lies close to one centroid, so its nearest centroid is unambiguous.
    owners = rng.integers(clusters, size=num_points)
    noise = 0.05 * rng.standard_normal((num_points, dim))
    data = (centroids[owners] + noise).astype(np.float32)
    scores = data @ centroids.T
    if metric == "l2":
        scores -= 0.5 * np.einsum("cd,cd->c", centroids, centroids)
    nearest = np.argmax(scores, axis=1).astype(np.uint32)
    index = IvfIndex(dim, clusters, nbits=32, metric=metric, routing="hnsw")
    index.set_centroids(centroids, num_threads=1)
    index.add(centroids[:1], cluster_ids=np.zeros(1, dtype=np.uint32), num_threads=1)
    base = tmp_path / "base.index"
    index.save(str(base))
    saved = {}
    for name, kwargs in (("routed", {}), ("nearest", {"cluster_ids": nearest})):
        # Reloading gives both copies the same rotator and routing graph.
        copy = IvfIndex.load(str(base))
        copy.add(data, num_threads=2, **kwargs)
        path = tmp_path / f"{name}.index"
        copy.save(str(path))
        saved[name] = path.read_bytes()
    # The 768-centroid assignment window should find the nearest centers here.
    assert saved["routed"] == saved["nearest"]


@pytest.mark.parametrize("metric", ["l2", "ip"])
@pytest.mark.parametrize("damage", ["entry", "neighbor", "level"])
def test_hnsw_rejects_corrupt_routing_graph(tmp_path, metric, damage):
    count, dim = 64, 64
    data = np.random.default_rng(42).standard_normal((count, dim)).astype(np.float32)
    index = IvfIndex(dim, count, nbits=4, metric=metric, routing="hnsw")
    index.set_centroids(data)
    index.add(data, cluster_ids=np.arange(count, dtype=np.uint32), num_threads=1)
    expected = index.search(data[:2], 1, 4, num_threads=1)
    path = tmp_path / "centroids.index"
    index.save(str(path))
    saved = path.read_bytes()
    # The graph is hnswlib's layout, in a section that has no checksum.
    graph_offset, _ = format2_file.sections(saved)[format2_file.IVF_HNSW_ROUTING]
    original = format2_file.section(saved, format2_file.IVF_HNSW_ROUTING)
    damaged = bytearray(original)
    # hnswlib writes native POD fields individually, with no inter-field padding.
    size_t_bytes = struct.calcsize("@N")
    level_offset = 6 * size_t_bytes
    entry_offset = level_offset + struct.calcsize("@i")
    if damage == "entry":
        capacity = struct.unpack_from("@N", original, size_t_bytes)[0]
        struct.pack_into("@I", damaged, entry_offset, capacity)
        message = "Invalid HNSW centroid entry point or maximum level"
    elif damage == "neighbor":
        header_bytes = entry_offset + 4 + 4 * size_t_bytes + 8
        struct.pack_into("@H", damaged, header_bytes, 1)
        struct.pack_into("@I", damaged, header_bytes + 4, count)
        message = "Invalid HNSW centroid neighbor or target level"
    else:
        max_level = struct.unpack_from("@i", original, level_offset)[0]
        struct.pack_into("@i", damaged, level_offset, max_level + 1)
        message = "Invalid HNSW centroid level structure"
    file = bytearray(saved)
    file[graph_offset : graph_offset + len(damaged)] = damaged
    path.write_bytes(file)
    with pytest.raises(RuntimeError, match=f"^{message}$"):
        IvfIndex.load(str(path))
    path.write_bytes(saved)
    loaded = IvfIndex.load(str(path))
    actual = loaded.search(data[:2], 1, 4, num_threads=1)
    for left, right in zip(expected, actual):
        np.testing.assert_array_equal(left, right)


# Routing is independent of bit width; retain each distinct reranking storage path.
@pytest.mark.parametrize(
    "initializer,bits,metric",
    [
        (mode, bits, metric)
        for mode in ("flat", "flat_rabitq", "hnsw")
        for bits in (1, 4, 32)
        for metric in ("l2", "ip")
    ]
    + [("auto", 4, "l2")],
)
def test_initializer_roundtrip_and_updates(tmp_path, metric, bits, initializer):
    rng = np.random.default_rng(773)
    dim, count = 65, 33
    data = rng.standard_normal((count + 1, dim)).astype(np.float32)
    data /= np.linalg.norm(data, axis=1, keepdims=True)
    index = IvfIndex(dim, count, nbits=bits, metric=metric, routing=initializer)
    resolved = "flat" if initializer == "auto" else initializer
    assert index.routing == resolved
    index.set_centroids(data[:count])
    index.add(
        data[:count], cluster_ids=np.arange(count, dtype=np.uint32), num_threads=2
    )
    queries = data[[0, 17, 32]]
    expected = index.search(queries, 3, 7, num_threads=2)
    np.testing.assert_array_equal(expected[0][:, 0], [0, 17, 32])
    path = tmp_path / "索引.index"
    index.save(str(path))
    payload = path.read_bytes()
    assert payload[:8] == format2_file.MAGIC
    params = format2_file.section(payload, format2_file.IVF_PARAMS)
    stored = {"flat": 1, "flat_rabitq": 2, "hnsw": 3}[resolved]
    assert int.from_bytes(params[8:12], "little") == stored
    assert format2_file.IVF_ROUTING[stored] in format2_file.sections(payload)
    assert not Path(str(path) + ".hnsw").exists()
    loaded = IvfIndex.load(str(path))
    assert loaded.routing == resolved
    actual = loaded.search(queries, 3, 7, num_threads=2)
    for left, right in zip(expected, actual):
        np.testing.assert_array_equal(left, right)
    loaded.save(str(path))
    assert path.read_bytes() == payload
    for obj in (index, loaded):
        obj.add(data[count:], num_threads=2)
        obj.remove(np.array([0], dtype=np.uint32))
        assert obj.routing == resolved
    for left, right in zip(index.search(queries, 3, 7), loaded.search(queries, 3, 7)):
        np.testing.assert_array_equal(left, right)
    loaded.save(str(path))
    assert IvfIndex.load(str(path)).routing == resolved


@pytest.mark.parametrize(
    "clusters,expected",
    [
        (4999, "flat"),
        (5000, "flat_rabitq"),
        (19999, "flat_rabitq"),
        (20000, "flat_rabitq"),
        (59999, "flat_rabitq"),
        (60000, "hnsw"),
    ],
)
def test_auto_initializer_thresholds(clusters, expected):
    assert IvfIndex(64, clusters, nbits=1).routing == expected
    for mode in ("flat", "flat_rabitq", "hnsw"):
        assert IvfIndex(64, clusters, nbits=1, routing=mode).routing == mode


# Historical routing depends only on the cluster count, and both storage widths'
# legacy headers are covered below the threshold, so the costly 20000-centroid
# HNSW case is built for one width.
@pytest.fixture(
    scope="module",
    params=[
        (bits, clusters)
        for bits in (1, 32)
        for clusters in (3, 5000, 19999, 20000)
        if (bits, clusters) != (1, 20000)
    ],
    ids=lambda case: f"{case[0]}bit-{case[1]}clusters",
)
def historical_ivf(request):
    # The two format cases only read/search/save this source index. Share the
    # expensive historical HNSW construction; damaged files stay per-test.
    bits, clusters = request.param
    centroids = (
        np.random.default_rng(43).standard_normal((clusters, 64)).astype(np.float32)
    )
    historical = "flat" if clusters < 20000 else "hnsw"
    index = IvfIndex(64, clusters, nbits=bits, routing=historical)
    index.set_centroids(centroids)
    index.add(centroids[:3], cluster_ids=np.arange(3, dtype=np.uint32), num_threads=2)
    return index, centroids[:3].copy()


@pytest.mark.parametrize("format_version", ["v1", "legacy"])
def test_legacy_formats_infer_historical_initializer(
    tmp_path, historical_ivf, format_version
):
    index, queries = historical_ivf
    path = tmp_path / "v1.index"
    index.save(str(path))
    # Format 2 honors the stored type even when today's Auto would choose differently.
    assert IvfIndex.load(str(path)).routing == index.routing
    # Build the earlier layouts from the RABQIDX1 version 2 layout of 0.8. HNSW
    # routing, chosen from 20000 clusters, lives in the sidecar of all three. They
    # cannot hold this index's FHT/block rotation, so the converter substitutes an
    # FHT/Kac one: the older layouts must load as the same index as version 2.
    main, sidecar = format2_file.to_rabqidx1(path.read_bytes())
    if sidecar is not None:
        Path(str(path) + ".hnsw").write_bytes(sidecar)
    path.write_bytes(main)
    # RABQIDX1 version 2 also records the routing type.
    version2 = IvfIndex.load(str(path))
    assert version2.routing == index.routing
    payload = bytearray(main)
    if format_version == "v1":
        # v1 has the same payload but no initializer field after padded_dim.
        del payload[24:28]
        payload[8:12] = (1).to_bytes(4, "little")
    else:
        # Dimension 64 also matches the padding inferred by both older formats.
        payload = payload[28:]
        if index.nbits == 32:
            payload = b"RBFQRAW1" + (1).to_bytes(4, "little") + payload
    path.write_bytes(payload)
    loaded = IvfIndex.load(str(path))
    assert loaded.routing == index.routing
    for left, right in zip(
        version2.search(queries, 1, 2), loaded.search(queries, 1, 2)
    ):
        np.testing.assert_array_equal(left, right)


def test_initializer_rejects_invalid_argument():
    with pytest.raises(ValueError, match="^routing must be"):
        IvfIndex(64, 1, nbits=1, routing="unknown")


@pytest.mark.parametrize("initializer", ["flat", "flat_rabitq"])
def test_explicit_flat_routing_above_historical_threshold(tmp_path, initializer):
    centroids = np.zeros((20000, 64), dtype=np.float32)
    centroids[17, 0] = 1
    index = IvfIndex(64, len(centroids), nbits=32, routing=initializer)
    index.set_centroids(centroids)
    index.add(centroids[17:18], cluster_ids=np.array([17], np.uint32), num_threads=2)
    path = tmp_path / "large.index"
    index.save(str(path))
    assert not Path(str(path) + ".hnsw").exists()
    for obj in (index, IvfIndex.load(str(path))):
        assert obj.routing == initializer
        ids, distances = obj.search(centroids[17:18], 1, 1)
        np.testing.assert_array_equal(ids, [[0]])
        np.testing.assert_array_equal(distances, [[0]])


@pytest.mark.parametrize("damage", ["auto", "unknown", "truncated_initializer"])
def test_initializer_rejects_invalid_persistence(tmp_path, damage):
    data = np.zeros((3, 65), dtype=np.float32)
    index = IvfIndex(65, 1, nbits=1, routing="flat_rabitq")
    index.set_centroids(data[:1])
    index.add(data, cluster_ids=np.zeros(3, dtype=np.uint32), num_threads=1)
    path = tmp_path / "bad.index"
    index.save(str(path))
    payload = bytearray(path.read_bytes())
    if damage in ("auto", "unknown"):
        offset, _ = format2_file.sections(payload)[format2_file.IVF_PARAMS]
        value = 0 if damage == "auto" else 99
        payload[offset + 8 : offset + 12] = value.to_bytes(4, "little")
        format2_file.reseal(payload)
        message = "IVF index file has invalid routing parameters"
    else:
        # The routing data holds the centroids, the mean and the physical code batch.
        offset, size = format2_file.sections(payload)[259]
        payload = payload[: offset + size - 1]
        message = "IVF index file section kind 259 lies outside the file"
    path.write_bytes(payload)
    with pytest.raises(RuntimeError, match=f"^{message}$"):
        IvfIndex.load(str(path))

    # The RABQIDX1 layout of earlier releases rejects the same damage.
    index.save(str(path))
    legacy = bytearray(format2_file.to_rabqidx1(path.read_bytes())[0])
    if damage in ("auto", "unknown"):
        legacy[24:28] = (0 if damage == "auto" else 99).to_bytes(4, "little")
        message = "^Invalid IVF initializer type in index file$"
    else:
        legacy = legacy[: 28 + 4 * 8 + 2 + 8 + 96 // 2 + 96 * 4 + 1]
        message = None  # the stream failure message depends on the standard library
    path.write_bytes(legacy)
    with pytest.raises(RuntimeError, match=message):
        IvfIndex.load(str(path))


@pytest.mark.parametrize("clusters", [5000, 20000, 59999])
def test_auto_flat_rabitq_persists_actual_routing(tmp_path, clusters):
    centroids = np.zeros((clusters, 64), dtype=np.float32)
    centroids[17, 0] = 1
    index = IvfIndex(64, clusters, nbits=32)
    index.set_centroids(centroids)
    index.add(centroids[17:18], cluster_ids=np.array([17], np.uint32), num_threads=2)
    path = tmp_path / "auto.index"
    index.save(str(path))
    assert not Path(str(path) + ".hnsw").exists()
    for obj in (index, IvfIndex.load(str(path))):
        assert obj.routing == "flat_rabitq"
        ids, distances = obj.search(centroids[17:18], 1, 1)
        np.testing.assert_array_equal(ids, [[0]])
        np.testing.assert_array_equal(distances, [[0]])
