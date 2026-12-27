"""Frozen historical writer outputs must remain searchable with current wheels."""

import hashlib
import json
import struct
from pathlib import Path

import format2_file
import numpy as np
import pytest
import rabitqlib
from rabitqlib import HnswIndex, IvfIndex, SymqgIndex, quant

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "persistence"
NAMES = [
    f"{kind}_{metric}"
    for kind in ("ivf4", "ivf32", "hnsw4", "qg0", "qg4", "qg8")
    for metric in ("l2", "ip")
]


def reference(name):
    path = FIXTURES / "v0.5.2" / f"{name}.index"
    lines = path.with_suffix(".expected").read_text().splitlines()
    count, dim, nq, k = map(int, lines[0].split())
    queries = np.fromstring(lines[1], sep=" ", dtype=np.float32).reshape(nq, dim)
    results = np.loadtxt(lines[2:])
    ids = results[:, 0].astype(np.uint32).reshape(nq, k)
    distances = results[:, 1].astype(np.float32).reshape(nq, k)
    cls = (
        IvfIndex
        if name.startswith("ivf")
        else (HnswIndex if name.startswith("hnsw") else SymqgIndex)
    )
    options = {"nprobe": 1} if name.startswith("ivf") else {"ef_search": 64}
    return path, cls, count, queries, ids, distances, options


def test_fixture_hashes_match_pinned_manifest():
    registered = set()
    for path in sorted(FIXTURES.rglob("manifest.json")):
        manifest = json.loads(path.read_text())
        assert manifest["sha256"], path
        for filename, digest in manifest["sha256"].items():
            assert filename not in registered, filename
            registered.add(filename)
            assert (
                hashlib.sha256((FIXTURES / filename).read_bytes()).hexdigest() == digest
            ), filename
    expected = {
        path.relative_to(FIXTURES).as_posix()
        for suffix in ("*.index", "*.hnsw", "*.ssd", "*.expected")
        for path in FIXTURES.rglob(suffix)
    }
    assert expected
    assert registered == expected


@pytest.mark.parametrize("name", NAMES)
def test_historical_load_search_and_resave(name, tmp_path):
    path, cls, count, queries, ids, distances, options = reference(name)
    original = cls.load(str(path))
    destination = tmp_path / "migrated.index"
    original.save(str(destination))
    for index in (original, cls.load(str(destination))):
        assert index.dim == 65
        assert index.metric == name.rsplit("_", 1)[1]
        assert index.num_stored_points == count
        assert index.num_points == count - (0 if cls is SymqgIndex else 1)
        if cls is HnswIndex:
            assert index.capacity >= index.num_stored_points
        actual_ids, actual_distances = index.search(queries, 5, **options)
        np.testing.assert_array_equal(actual_ids, ids)
        # Distances may differ across AVX2, AVX-512, NEON, and compiler reductions.
        np.testing.assert_allclose(actual_distances, distances, rtol=2e-4, atol=2e-4)
        if cls in (IvfIndex, HnswIndex):
            assert not np.any(actual_ids == 0)  # Historical removal markers survive.
    damaged = tmp_path / "truncated.index"
    damaged.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(RuntimeError):
        cls.load(str(damaged))


@pytest.mark.parametrize("name", ["ivf32_l2", "qg4_l2", "qg8_l2"])
def test_unknown_historical_version_is_rejected(name, tmp_path):
    path, cls, *_ = reference(name)
    damaged = bytearray(path.read_bytes())
    struct.pack_into("<I", damaged, 8, 0xFFFFFFFF)
    destination = tmp_path / "unknown-version.index"
    destination.write_bytes(damaged)
    message = (
        "Unsupported raw IVF index version"
        if cls is IvfIndex
        else "QuantizedGraph file version is unsupported"
    )
    with pytest.raises(RuntimeError, match=f"^{message}$"):
        cls.load(str(destination))


@pytest.mark.parametrize("name", ["ivf4_l2", "ivf4_ip", "ivf32_l2", "ivf32_ip"])
def test_ivf_v1_header_uses_historical_payload_and_padding(name, tmp_path):
    path, cls, count, queries, ids, distances, options = reference(name)
    raw = name.startswith("ivf32")
    # The intermediate IVF v1 layout prepends explicit padding to the same
    # historical payload. This synthetic header test complements frozen files;
    # it never calls the current writer to manufacture its input.
    payload = path.read_bytes()[12:] if raw else path.read_bytes()
    header = struct.pack("<QIIQ", 0x3158444951424152, 1, int(raw), 128)
    destination = tmp_path / "ivf-v1.index"
    destination.write_bytes(header + payload)
    index = cls.load(str(destination))
    assert index.routing == "flat"
    assert index.num_stored_points == count
    assert index.num_points == count - 1
    actual_ids, actual_distances = index.search(queries, 5, **options)
    np.testing.assert_array_equal(actual_ids, ids)
    np.testing.assert_allclose(actual_distances, distances, rtol=2e-4, atol=2e-4)
    damaged = bytearray(header + payload)
    struct.pack_into("<I", damaged, 8, 99)
    destination.write_bytes(damaged)
    with pytest.raises(RuntimeError, match="^Unsupported IVF index version$"):
        cls.load(str(destination))
    damaged = bytearray(header + payload)
    struct.pack_into("<Q", damaged, 16, 80)
    destination.write_bytes(damaged)
    with pytest.raises(
        RuntimeError, match="^Invalid padded dimension in IVF index file$"
    ):
        cls.load(str(destination))


# The last IVF layout before format 2: RABQIDX1 version 2 and the HNSW sidecar.
V083_IVF = [
    ("ivf4_flat_l2", "flat"),
    ("ivf7_flatrabitq_ip", "flat_rabitq"),
    ("ivf4_hnsw_l2", "hnsw"),
    ("ivf32_hnsw_ip", "hnsw"),
    ("ivf1_flat_matrix_l2", "flat"),
]


@pytest.mark.parametrize("name,initializer", V083_IVF)
def test_v083_ivf_loads_and_migrates_without_loss(name, initializer, tmp_path):
    path = FIXTURES / "v0.8.3" / f"{name}.index"
    lines = path.with_suffix(".expected").read_text().splitlines()
    count, dim, nq, k = map(int, lines[0].split())
    queries = np.fromstring(lines[1], sep=" ", dtype=np.float32).reshape(nq, dim)
    results = np.loadtxt(lines[2:])
    ids = results[:, 0].astype(np.uint32).reshape(nq, k)
    distances = results[:, 1].astype(np.float32).reshape(nq, k)

    index = IvfIndex.load(str(path))
    assert index.routing == initializer
    assert index.num_stored_points == count
    assert index.num_points == count - 1
    destination = tmp_path / "migrated.index"
    index.save(str(destination))
    assert not Path(str(destination) + ".hnsw").exists()
    for loaded in (index, IvfIndex.load(str(destination))):
        actual_ids, actual_distances = loaded.search(queries, k, nprobe=4)
        np.testing.assert_array_equal(actual_ids, ids)
        np.testing.assert_allclose(actual_distances, distances, rtol=2e-4, atol=2e-4)

    # Format 2 keeps every byte: converting back reproduces the 0.8.3 files, which
    # also checks the converter that other tests use to build earlier layouts.
    main, sidecar = format2_file.to_rabqidx1(destination.read_bytes())
    assert main == path.read_bytes()
    original_sidecar = Path(str(path) + ".hnsw")
    if initializer == "hnsw":
        assert sidecar == original_sidecar.read_bytes()
    else:
        assert sidecar is None and not original_sidecar.exists()


# The last HNSW-RaBitQ and SymphonyQG layouts before format 2.
V083_GRAPHS = ["hnsw1_l2", "hnsw5_ip", "hnsw9_l2", "qg0_ip", "qg4_l2", "qg8_ip"]
V083_GRAPHS += ["qg4_matrix_l2"]


@pytest.mark.parametrize("name", V083_GRAPHS)
def test_v083_graphs_load_and_migrate(name, tmp_path):
    path = FIXTURES / "v0.8.3" / f"{name}.index"
    lines = path.with_suffix(".expected").read_text().splitlines()
    count, dim, nq, k = map(int, lines[0].split())
    queries = np.fromstring(lines[1], sep=" ", dtype=np.float32).reshape(nq, dim)
    results = np.loadtxt(lines[2:])
    ids = results[:, 0].astype(np.uint32).reshape(nq, k)
    distances = results[:, 1].astype(np.float32).reshape(nq, k)
    cls = HnswIndex if name.startswith("hnsw") else SymqgIndex

    original = cls.load(str(path))
    assert original.seed is None  # earlier layouts do not record it
    if cls is SymqgIndex:
        assert (original.ef_construction, original.init) == (None, None)
    destination = tmp_path / "migrated.index"
    original.save(str(destination))
    assert destination.read_bytes()[:8] == format2_file.MAGIC
    for index in (original, cls.load(str(destination))):
        assert index.num_stored_points == count
        assert index.num_points == count - (1 if cls is HnswIndex else 0)
        assert index.seed is None
        actual_ids, actual_distances = index.search(queries, k, ef_search=64)
        np.testing.assert_array_equal(actual_ids, ids)
        np.testing.assert_allclose(actual_distances, distances, rtol=2e-4, atol=2e-4)


# Index format 2 as release v0.9.0 wrote it; the bits follow the kind and the metric
# ends each name. IVF-RaBitQ and HNSW-RaBitQ files have points 0 and 32 removed.
V090 = {
    "ivf4_flat_l2": "flat",
    "ivf7_flatrabitq_cosine": "flat_rabitq",
    "ivf32_hnsw_ip": "hnsw",
    "ivf1_flat_matrix_l2": "flat",
    "hnsw1_l2": None,
    "hnsw5_cosine": None,
    "hnsw9_ip": None,
    "qg32_ip": None,
    "qg4_cosine": None,
    "qg8_l2": None,
    "qg4_matrix_l2": None,
}


# The FHT/block rotator, method 3, that 0.10 writes into new indexes, in the same cases
# without the matrix rotator.
V0100 = {name: routing for name, routing in V090.items() if "matrix" not in name}


def writer_version(data):
    return data[112:128].rstrip(b"\0").decode()


@pytest.mark.parametrize("name", V090)
def test_v090_format2_loads_with_recorded_settings(name, tmp_path):
    check_format2_fixture(
        "v0.9.0", name, V090[name], 2 if "matrix" in name else 1, tmp_path
    )


@pytest.mark.parametrize("name", V0100)
def test_v0100_format2_loads_with_recorded_settings(name, tmp_path):
    check_format2_fixture("v0.10.0", name, V0100[name], 3, tmp_path)


def check_format2_fixture(release, name, routing, rotator_method, tmp_path):
    path = FIXTURES / release / f"{name}.index"
    lines = path.with_suffix(".expected").read_text().splitlines()
    count, dim, nq, k = map(int, lines[0].split())
    queries = np.fromstring(lines[1], sep=" ", dtype=np.float32).reshape(nq, dim)
    results = np.loadtxt(lines[2:])
    ids = results[:, 0].astype(np.int64).reshape(nq, k)
    distances = results[:, 1].astype(np.float32).reshape(nq, k)
    if name.startswith("ivf"):
        cls, options, removed = IvfIndex, {"nprobe": 4}, 2
    elif name.startswith("hnsw"):
        cls, options, removed = HnswIndex, {"ef_search": 64}, 2
    else:
        cls, options, removed = SymqgIndex, {"ef_search": 64}, 0

    resaved = tmp_path / "resaved.index"
    original = cls.load(str(path))
    original.save(str(resaved))
    # The fixture names its release as the writer, a resave the current library. A resave
    # keeps the stored rotation, which the codes rely on.
    assert writer_version(path.read_bytes()) == release[1:]
    assert writer_version(resaved.read_bytes()) == rabitqlib.__version__
    assert format2_file.rotator_method(path.read_bytes()) == rotator_method
    assert format2_file.rotator_method(resaved.read_bytes()) == rotator_method
    assert not path.with_name(path.name + ".hnsw").exists()
    assert not resaved.with_name(resaved.name + ".hnsw").exists()
    for index in (original, cls.load(str(resaved))):
        assert (index.dim, index.metric, index.seed) == (dim, name.split("_")[-1], 42)
        assert index.nbits == int(name.split("_")[0].lstrip("ivfhnswqg"))
        assert index.num_stored_points == count
        assert index.num_points == count - removed
        if cls is IvfIndex:
            assert index.routing == routing
        elif cls is HnswIndex:
            assert (index.M, index.ef_construction) == (8, 64)
        else:
            assert (index.ef_construction, index.init) == (64, "pipnn")
        actual_ids, actual_distances = index.search(queries, k, **options)
        np.testing.assert_array_equal(actual_ids, ids)
        np.testing.assert_allclose(actual_distances, distances, rtol=2e-4, atol=2e-4)


def test_new_indexes_record_fht_block_rotation(tmp_path):
    data = np.random.default_rng(3).standard_normal((40, 65)).astype(np.float32)
    ivf = IvfIndex(65, 2, nbits=4, seed=1)
    ivf.train(data)
    ivf.add(data)
    hnsw = HnswIndex(65, nbits=4, num_clusters=2, seed=1)
    hnsw.train(data)
    hnsw.add(data)
    qg = SymqgIndex(65, max_degree=32, seed=1)
    qg.add(data)
    for name, index in (("ivf", ivf), ("hnsw", hnsw), ("qg", qg)):
        path = tmp_path / f"{name}.index"
        index.save(str(path))
        assert format2_file.rotator_method(path.read_bytes()) == 3, name
        loaded = type(index).load(str(path))
        for left, right in zip(index.search(data[:3], 5), loaded.search(data[:3], 5)):
            np.testing.assert_array_equal(left, right)


def test_rejected_files_raise_format_error(tmp_path):
    assert issubclass(rabitqlib.FormatError, ValueError)
    assert issubclass(rabitqlib.FormatError, RuntimeError)
    assert rabitqlib.FormatError.__module__ == "rabitqlib"
    assert quant.FormatError is rabitqlib.FormatError
    for name, cls in [
        ("ivf4_flat_l2", IvfIndex),
        ("hnsw1_l2", HnswIndex),
        ("qg4_l2", SymqgIndex),
    ]:
        legacy = (FIXTURES / "v0.8.3" / f"{name}.index").read_bytes()
        damaged = tmp_path / f"{name}.index"
        damaged.write_bytes(legacy[: len(legacy) // 2])
        with pytest.raises(rabitqlib.FormatError):
            cls.load(str(damaged))
        migrated = tmp_path / f"{name}-format2.index"
        cls.load(str(FIXTURES / "v0.8.3" / f"{name}.index")).save(str(migrated))
        payload = migrated.read_bytes()
        migrated.write_bytes(payload[:-1])
        with pytest.raises(rabitqlib.FormatError, match="index file"):
            cls.load(str(migrated))
    # Damaged headers that pass the size checks, as in the C++ historical tests.
    ivf = (FIXTURES / "v0.8.3" / "ivf4_flat_l2.index").read_bytes()
    qg = bytearray((FIXTURES / "v0.8.3" / "qg4_l2.index").read_bytes())
    struct.pack_into("<Q", qg, 28, 33)  # an FHT/Kac dimension below 64
    migrated = tmp_path / "qg4_l2-resaved.index"
    SymqgIndex.load(str(FIXTURES / "v0.8.3" / "qg4_l2.index")).save(str(migrated))
    params = bytearray(migrated.read_bytes())
    offset, _ = format2_file.sections(params)[format2_file.QG_PARAMS]
    struct.pack_into("<Q", params, offset, 2**30)  # degree bound
    struct.pack_into("<Q", params, 88, 2**31)  # point count
    format2_file.reseal(params)
    for cls, data, message in [
        (IvfIndex, ivf[:20], "IVF index file is truncated"),
        (SymqgIndex, bytes(qg), "Unsupported dimension for FhtKacRotator"),
        (SymqgIndex, bytes(params), "records too large to address"),
    ]:
        damaged = tmp_path / "header.index"
        damaged.write_bytes(data)
        with pytest.raises(rabitqlib.FormatError, match=message):
            cls.load(str(damaged))
    # Failing to open a file is not a format error.
    with pytest.raises(RuntimeError) as missing:
        IvfIndex.load(str(tmp_path / "missing.index"))
    assert not isinstance(missing.value, rabitqlib.FormatError)


def test_non_ascii_writer_version_still_raises_format_error(tmp_path):
    # Readers do not validate writer_version, but its bytes reach the message.
    migrated = tmp_path / "ivf.index"
    IvfIndex.load(str(FIXTURES / "v0.8.3" / "ivf4_flat_l2.index")).save(str(migrated))
    data = bytearray(migrated.read_bytes())
    data[112:128] = b"0.9\xff\x01".ljust(16, b"\0")
    data[16:24] = (4).to_bytes(8, "little")  # an unknown incompat feature bit
    format2_file.reseal(data)
    migrated.write_bytes(bytes(data))
    with pytest.raises(
        rabitqlib.FormatError, match=r"written by rabitqlib 0\.9\\xff\\x01$"
    ):
        IvfIndex.load(str(migrated))


def test_untrained_hnsw_file_from_v072_loads_and_trains(tmp_path):
    # The C++ API of releases before 0.8 could save an index before training it;
    # without centroids or a recorded seed, the first add cannot train it.
    index = HnswIndex.load(str(FIXTURES / "v0.7.2" / "hnsw4_empty_l2.index"))
    assert (len(index), index.dim, index.nbits, index.metric) == (0, 65, 4, "l2")
    assert (index.capacity, index.num_clusters, index.seed) == (130, 16, None)
    assert not index.is_trained
    data = np.random.default_rng(21).normal(size=(200, 65)).astype(np.float32)
    with pytest.raises(
        RuntimeError,
        match="^HnswIndex loaded from an untrained file must be trained before add; "
        "call train or set_centroids$",
    ):
        index.add(data, num_threads=1)
    with pytest.raises(
        RuntimeError,
        match="^HnswIndex loaded from an untrained file must be trained before "
        "cluster_id_of; call train or set_centroids$",
    ):
        index.cluster_id_of(0)
    empty = HnswIndex.load(str(FIXTURES / "v0.7.2" / "hnsw4_empty_l2.index"))
    empty.shrink_to_fit()
    assert empty.capacity == 1
    index.train(data, num_threads=1)
    index.add(data, num_threads=1)
    ids, _ = index.search(data[:3], 5)
    resaved = tmp_path / "resaved.index"
    index.save(str(resaved))
    reloaded = HnswIndex.load(str(resaved))
    assert reloaded.is_trained
    assert len(reloaded) == 200
    assert reloaded.num_clusters == 16
    np.testing.assert_array_equal(reloaded.search(data[:3], 5)[0], ids)


def test_hnsw_cluster_id_of_follows_labels_that_differ_from_slots(tmp_path):
    # Releases up to 0.9 saved files in which points are not in the slots of their
    # labels: a multi-threaded first add, or construct, took slots in thread order. No
    # frozen fixture has such labels, so reverse them in a copy of a v0.8.3 file, whose
    # header gives the record layout.
    source = FIXTURES / "v0.8.3" / "hnsw1_l2.index"
    data = bytearray(source.read_bytes())
    count, padded_dim, num_clusters = (
        struct.unpack_from("<Q", data, offset)[0] for offset in (8, 24, 32)
    )
    (links_bytes,) = struct.unpack_from("<Q", data, 65)  # the cluster ID follows
    (label_offset,) = struct.unpack_from("<I", data, 89)
    (record_bytes,) = struct.unpack_from("<Q", data, 93)
    records = 157 + num_clusters * padded_dim * 4
    assert count == 130
    clusters = []  # by slot, with the removal mark
    for slot in range(count):
        record = records + slot * record_bytes
        assert struct.unpack_from("<I", data, record + label_offset)[0] == slot
        clusters.append(struct.unpack_from("<I", data, record + links_bytes)[0])
        struct.pack_into("<I", data, record + label_offset, count - 1 - slot)
    removed = 0x80000000
    assert clusters == [1 | removed] + [2] * 32 + [3] * 97
    path = tmp_path / "reversed_labels.index"
    path.write_bytes(data)

    index = HnswIndex.load(path)
    by_label = [cluster & ~removed for cluster in reversed(clusters)]
    assert [index.cluster_id_of(label) for label in range(count)] == by_label
    assert index.cluster_id_of(129) == 1  # removed, on slot 0

    # The recorded queries find the same points under their new labels. The top 5
    # distances of these queries have no ties, so the order cannot change with the
    # labels, which break ties.
    lines = source.with_suffix(".expected").read_text().splitlines()
    _, dim, nq, k = map(int, lines[0].split())
    queries = np.fromstring(lines[1], sep=" ", dtype=np.float32).reshape(nq, dim)
    reference_ids = np.loadtxt(lines[2:])[:, 0].astype(np.int64).reshape(nq, k)
    original_ids, original_distances = HnswIndex.load(source).search(
        queries, k, ef_search=64
    )
    np.testing.assert_array_equal(original_ids, reference_ids)
    ids, distances = index.search(queries, k, ef_search=64)
    np.testing.assert_array_equal(ids, count - 1 - reference_ids)
    np.testing.assert_array_equal(distances, original_distances)
    assert index.remove([129]) == 0
