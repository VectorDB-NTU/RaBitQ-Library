"""Public input diagnostics and filesystem-path conversion contracts."""

import errno
import os
import stat
from collections import deque
from pathlib import Path

import numpy as np
import pytest
from rabitqlib import HnswIndex, IvfIndex, QGKMeans, RaBitQKMeans, SymqgIndex


class FilesystemPath:
    def __init__(self, value):
        self.value = value
        self.calls = 0

    def __fspath__(self):
        self.calls += 1
        return self.value


@pytest.fixture(scope="module", params=["ivf", "ivf_hnsw", "hnsw", "symqg"])
def built_index(request):
    data = np.random.default_rng(42).normal(size=(80, 64)).astype(np.float32)
    if request.param == "symqg":
        index = SymqgIndex(64, max_degree=32, ef_construction=40)
        index.add(data, num_threads=1)
    else:
        if request.param.startswith("ivf"):
            initializer = "hnsw" if request.param == "ivf_hnsw" else "flat"
            index = IvfIndex(64, 1, nbits=4, routing=initializer)
        else:
            index = HnswIndex(64, nbits=4, num_clusters=1)
        index.set_centroids(data.mean(axis=0, keepdims=True))
        index.add(data, cluster_ids=np.zeros(80, dtype=np.uint32), num_threads=1)
    return index, data[:2]


@pytest.mark.parametrize(
    "kind", ["str", "path", "fspath_str", "bytes", "bytearray", "fspath_bytes"]
)
def test_path_roundtrip(built_index, tmp_path, kind):
    index, queries = built_index
    filename = tmp_path / "索引 café 🐇.index"
    value = {
        "str": str(filename),
        "path": filename,
        "fspath_str": FilesystemPath(str(filename)),
        "bytes": os.fsencode(filename),
        "bytearray": bytearray(os.fsencode(filename)),
        "fspath_bytes": FilesystemPath(os.fsencode(filename)),
    }[kind]
    index.save(value)
    assert filename.is_file()
    if isinstance(value, FilesystemPath):
        assert value.calls == 1
    # Index format 2 keeps the HNSW routing graph inside the index file.
    assert not Path(str(filename) + ".hnsw").exists()
    restored = type(index).load(value)
    if isinstance(value, FilesystemPath):
        assert value.calls == 2
    expected = index.search(queries, 3, 32)
    actual = restored.search(queries, 3, 32)
    np.testing.assert_array_equal(actual[0], expected[0])
    np.testing.assert_allclose(actual[1], expected[1], rtol=1e-6, atol=1e-6)


def test_save_replaces_existing_files_without_leftovers(built_index, tmp_path):
    index, queries = built_index
    filename = tmp_path / "replaced.index"
    filename.write_bytes(b"stale")
    expected_files = {filename.name}
    if isinstance(index, IvfIndex) and index.routing == "hnsw":
        Path(str(filename) + ".hnsw").write_bytes(b"stale")
        expected_files.add(filename.name + ".hnsw")
    for _ in range(2):
        index.save(filename)
        assert {path.name for path in tmp_path.iterdir()} == expected_files
    restored = type(index).load(filename)
    expected = index.search(queries, 3, 32)
    actual = restored.search(queries, 3, 32)
    np.testing.assert_array_equal(actual[0], expected[0])
    np.testing.assert_allclose(actual[1], expected[1], rtol=1e-6, atol=1e-6)


@pytest.mark.skipif(
    os.name == "nt", reason="a path with a 255-character name needs long-path support"
)
def test_save_accepts_the_longest_file_name(built_index, tmp_path):
    index, queries = built_index
    # 255 bytes is the longest name that ext4, XFS, Btrfs and APFS accept, so no name
    # made by appending to it can be created.
    filename = tmp_path / ("n" * 249 + ".index")
    try:
        filename.write_bytes(b"stale")
    except OSError as error:
        pytest.skip(f"255-byte file names are unavailable here: {error}")
    filename.chmod(0o640)
    mode = stat.S_IMODE(filename.stat().st_mode)
    expected = index.search(queries, 3, 32)
    for replaced in (True, False):
        if not replaced:
            filename.unlink()
        index.save(filename)
        assert [path.name for path in tmp_path.iterdir()] == [filename.name]
        if replaced:
            assert stat.S_IMODE(filename.stat().st_mode) == mode
        actual = type(index).load(filename).search(queries, 3, 32)
        np.testing.assert_array_equal(actual[0], expected[0])
        np.testing.assert_allclose(actual[1], expected[1], rtol=1e-6, atol=1e-6)


@pytest.mark.skipif(os.name != "posix", reason="POSIX native path bytes")
def test_path_preserves_undecodable_bytes(built_index, tmp_path):
    index, queries = built_index
    raw = os.fsencode(tmp_path) + b"/index-\xff.bin"
    # POSIX does not guarantee that the filesystem accepts non-UTF-8 names.
    # Probe independently so binding failures below cannot become skips.
    try:
        descriptor = os.open(raw, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except OSError as error:
        if error.errno in (errno.EINVAL, errno.EILSEQ):
            pytest.skip(f"filesystem rejects non-UTF-8 filenames (errno {error.errno})")
        raise
    os.close(descriptor)
    os.unlink(raw)
    filename = Path(os.fsdecode(raw))
    index.save(filename)
    assert os.path.isfile(raw)
    restored = type(index).load(filename)
    np.testing.assert_array_equal(
        restored.search(queries, 3, 32)[0], index.search(queries, 3, 32)[0]
    )
    assert not os.path.exists(raw + b".hnsw")


@pytest.mark.parametrize(
    "name",
    [
        "索引 🐇.index",
        pytest.param(
            "index-\udcff.bin",  # the byte 0xff
            marks=pytest.mark.skipif(os.name != "posix", reason="POSIX path bytes"),
        ),
    ],
)
def test_open_failures_name_the_path(built_index, tmp_path, name):
    index, _ = built_index
    path = str(tmp_path / "missing" / name)
    for operation in (index.save, type(index).load):
        with pytest.raises(RuntimeError) as error:
            operation(path)
        assert type(error.value) is RuntimeError
        assert str(error.value).endswith(f": {path}")


@pytest.mark.skipif(os.name != "posix", reason="POSIX path bytes")
def test_filesystem_errors_keep_non_utf8_paths(tmp_path):
    path = str(tmp_path / ("\udcff" + "a" * 300))  # the byte 0xff; too long to query
    with pytest.raises(RuntimeError) as error:
        SymqgIndex.load(path)
    assert type(error.value) is RuntimeError
    assert path in str(error.value)


@pytest.mark.parametrize("built_index", ["ivf_hnsw"], indirect=True)
@pytest.mark.parametrize(
    "value", [object(), FilesystemPath(123), FilesystemPath(bytearray(b"index"))]
)
def test_invalid_paths_raise_type_error(built_index, value):
    index, _ = built_index
    with pytest.raises(TypeError):
        index.save(value)
    with pytest.raises(TypeError):
        type(index).load(value)


@pytest.mark.parametrize(
    "built_index,kind",
    [
        ("ivf_hnsw", "str"),
        ("ivf_hnsw", "bytes"),
        ("ivf_hnsw", "bytearray"),
        ("ivf_hnsw", "pathlike"),
        ("hnsw", "str"),
        ("symqg", "str"),
    ],
    indirect=["built_index"],
)
def test_embedded_null_does_not_truncate_path(built_index, tmp_path, kind):
    index, _ = built_index
    filename = tmp_path / "untouched.index"
    filename.write_bytes(b"unchanged")
    value = str(filename) + "\0suffix"
    if kind == "bytes":
        value = os.fsencode(value)
    elif kind == "bytearray":
        value = bytearray(os.fsencode(value))
    elif kind == "pathlike":
        value = FilesystemPath(value)
    for operation in (index.save, type(index).load):
        with pytest.raises(
            ValueError, match="^path must not contain embedded null bytes$"
        ):
            operation(value)
        assert filename.read_bytes() == b"unchanged"
        assert not Path(str(filename) + ".hnsw").exists()


@pytest.mark.parametrize("built_index", ["ivf_hnsw", "hnsw", "symqg"], indirect=True)
def test_fspath_exception_is_preserved(built_index):
    class BrokenPath:
        def __fspath__(self):
            raise RuntimeError("fspath failed")

    index, _ = built_index
    for operation in (index.save, type(index).load):
        with pytest.raises(RuntimeError, match="^fspath failed$"):
            operation(BrokenPath())


@pytest.mark.parametrize("model", [QGKMeans, RaBitQKMeans])
def test_unknown_keyword_names_public_constructor(model):
    with pytest.raises(AttributeError) as error:
        model(64, 40, niterr=2)
    assert (
        str(error.value)
        == f"{model.__name__}() got an unexpected keyword argument 'niterr'"
    )


@pytest.mark.parametrize("model", [QGKMeans, RaBitQKMeans])
@pytest.mark.parametrize("value", ["two", -1])
def test_keyword_conversion_names_public_parameter(model, value):
    with pytest.raises(TypeError) as error:
        model(64, 40, niter=value)
    assert (
        str(error.value)
        == f"{model.__name__}() could not convert parameter 'niter' from {type(value).__name__}"
    )


@pytest.mark.parametrize("built_index", ["ivf_hnsw"], indirect=True)
def test_integer_id_dtype_diagnostic(built_index):
    index, _ = built_index
    assert isinstance(index, IvfIndex)
    with pytest.raises(ValueError) as error:
        index.remove(np.array([1.5], dtype=np.float32))  # type: ignore[arg-type]
    assert str(error.value) == "ids must contain integers; got dtype float32"


class IntegerArrayLike:
    """Converts to integers through __array__ but iterates as booleans."""

    def __array__(self, dtype=None, copy=None):
        return np.array([0, 1], dtype=np.int64)

    def __len__(self):
        return 2

    def __getitem__(self, position):
        if position >= 2:
            raise IndexError(position)
        return True


class ListClearingInt(int):
    """An integer whose __class__ lookup empties the list that holds it."""

    calls = 0
    target: list = []

    @property  # type: ignore[override]
    def __class__(self):
        ListClearingInt.calls += 1
        ListClearingInt.target.clear()
        return int


def two_cluster_index(index_kind):
    if index_kind == "ivf":
        index = IvfIndex(64, 2, nbits=4)
    else:
        index = HnswIndex(64, num_clusters=2, M=2, ef_construction=10, nbits=4)
    index.set_centroids(np.zeros((2, 64), np.float32))
    return index


@pytest.mark.parametrize("index_kind", ["ivf", "hnsw"])
@pytest.mark.parametrize(
    "ids,position,type_name",
    [
        ([3, True], 1, "bool"),
        ((3, True), 1, "bool"),
        (deque([3, True]), 1, "bool"),
        ([np.int64(3), False], 1, "bool"),
        ([3, np.True_], 1, type(np.True_).__name__),
        ([True, 2], 0, "bool"),
        ([3, np.array(True)], 1, "ndarray with dtype bool"),
        ([np.array(3), np.array(False)], 1, "ndarray with dtype bool"),
    ],
)
def test_integer_ids_reject_booleans_mixed_into_sequences(
    index_kind, ids, position, type_name
):
    index = two_cluster_index(index_kind)
    index.add(np.ones((4, 64), np.float32), cluster_ids=[0] * 4, num_threads=1)
    message = f"ids must contain integers; got {type_name} at position {position}"
    with pytest.raises(ValueError) as error:
        index.remove(ids)
    assert str(error.value) == message
    assert len(index) == 4
    with pytest.raises(ValueError) as error:
        index.add(np.ones((2, 64), np.float32), cluster_ids=ids, num_threads=1)
    assert str(error.value) == message.replace("ids", "cluster_ids", 1)
    assert len(index) == 4
    assert index.remove([0, np.int64(1)]) == 2
    assert index.remove(IntegerArrayLike()) == 0
    assert len(index) == 2


@pytest.mark.parametrize("built_index", ["ivf_hnsw"], indirect=True)
def test_integer_id_rank_is_reported_before_boolean_elements(built_index):
    index, _ = built_index
    with pytest.raises(ValueError) as error:
        index.remove([np.array([1]), np.array([True])])
    assert str(error.value) == "ids must be a 1D NumPy array; got shape (2, 1)"


@pytest.mark.parametrize("index_kind", ["ivf", "hnsw"])
def test_integer_id_boolean_scan_runs_no_element_code(index_kind):
    index = two_cluster_index(index_kind)
    index.add(np.ones((4, 64), np.float32), cluster_ids=[0] * 4, num_threads=1)
    ids = [ListClearingInt(0), 2, 3]
    ListClearingInt.calls = 0
    ListClearingInt.target = ids
    assert index.remove(ids) == 3
    assert ListClearingInt.calls == 0
    assert len(ids) == 3
    assert len(index) == 1


@pytest.mark.parametrize("built_index", ["ivf_hnsw"], indirect=True)
@pytest.mark.parametrize("shape", [(), (64,), (2, 1, 64)])
def test_query_rank_diagnostics(built_index, shape):
    index, _ = built_index
    with pytest.raises(ValueError) as error:
        index.search(np.zeros(shape, dtype=np.float32), 1, 32)
    assert str(error.value) == f"queries must be a 2D NumPy array; got shape {shape}"


def test_query_dimension_is_reported_before_k_and_breadth(built_index):
    index, queries = built_index
    narrow = queries[:, :-1]
    for call in (
        lambda: index.search(narrow, 0),
        lambda: index.search(narrow, 1, 0),
    ):
        with pytest.raises(
            ValueError, match="^query dimension does not match index dim"
        ):
            call()


def test_negative_search_options_raise_type_error(built_index):
    index, queries = built_index
    breadth = "nprobe" if isinstance(index, IvfIndex) else "ef_search"
    for call in (
        lambda: index.search(queries, -1),
        lambda: index.search(queries, 1, -1),
        lambda: index.search(queries, 1, **{breadth: -1}),
        lambda: index.search(queries, 1, num_threads=-1),
    ):
        with pytest.raises(TypeError, match="incompatible function arguments"):
            call()


@pytest.mark.parametrize("built_index", ["ivf_hnsw", "hnsw", "symqg"], indirect=True)
def test_path_callback_runs_before_access_guard(built_index, tmp_path):
    index, queries = built_index

    class UpdatingPath:
        def __fspath__(self):
            if isinstance(index, IvfIndex):
                index.reserve_cluster(0, index.num_stored_points)
            elif isinstance(index, HnswIndex):
                # An empty add still takes the write guard; a reserve within the
                # capacity would only read.
                index.add(np.empty((0, 64), dtype=np.float32))
            else:
                # add is SymphonyQG's only write. It takes the write guard and then
                # refuses a built graph; a guard still held would raise "busy".
                with pytest.raises(RuntimeError, match="incremental addition"):
                    index.add(np.zeros((1, 64), dtype=np.float32))
            return str(tmp_path / "callback.index")

    index.save(UpdatingPath())
    expected = index.search(queries, 3, 32)
    restored = type(index).load(tmp_path / "callback.index")
    np.testing.assert_array_equal(restored.search(queries, 3, 32)[0], expected[0])


@pytest.mark.parametrize("index_kind,dtype", [("ivf", np.uint32), ("hnsw", np.int64)])
def test_cluster_id_error_identifies_position(
    index_kind, dtype: type[np.int64] | type[np.uint32]
):
    if index_kind == "ivf":
        index = IvfIndex(64, 1, nbits=4)
    else:
        index = HnswIndex(64, nbits=8, num_clusters=1)
    index.set_centroids(np.zeros((1, 64)))
    ids = np.zeros(80, dtype=dtype)
    ids[-1] = 1
    with pytest.raises(ValueError) as error:
        index.add(np.zeros((80, 64)), cluster_ids=ids, num_threads=1)
    assert str(error.value) == (
        "cluster_ids must be in [0, num_clusters); expected [0, 1), "
        "invalid entry at index 79"
    )


@pytest.mark.parametrize("built_index", ["ivf_hnsw"], indirect=True)
@pytest.mark.parametrize(
    "value,description",
    [
        (np.array([["bad"]]), "ndarray with dtype <U3"),
        ([["bad"]], "list"),
        (object(), "object"),
    ],
)
def test_array_conversion_reports_target_dtype(built_index, value, description):
    index, _ = built_index
    with pytest.raises(ValueError) as error:
        index.search(value, 1, 32)
    assert (
        str(error.value)
        == "queries must be convertible to a NumPy array of dtype float32; got "
        + description
    )


@pytest.mark.parametrize(
    "value,message",
    [
        (np.nan, "must contain only finite values"),
        (np.inf, "must contain only finite values"),
        (-np.inf, "must contain only finite values"),
        (1e30, "exceeds the safe float32 coordinate range"),
    ],
)
def test_nonfinite_or_oversized_coordinates_are_rejected(built_index, value, message):
    index, queries = built_index
    before = index.num_points
    bad_queries = np.array(queries, copy=True)
    bad_queries[1, 3] = value
    with pytest.raises(ValueError, match=message):
        index.search(bad_queries, 3, 32)
    extra = np.random.default_rng(7).normal(size=(2, 64)).astype(np.float32)
    extra[0, 0] = value
    if isinstance(index, (IvfIndex, HnswIndex)):
        with pytest.raises(ValueError, match=message):
            index.add(extra, num_threads=1)
    assert index.num_points == before
    ids, distances = index.search(queries, 3, 32)
    assert ids.shape == (2, 3) and np.all(np.isfinite(distances))


@pytest.mark.parametrize("index_kind", ["ivf", "hnsw", "symqg"])
@pytest.mark.parametrize("value", [np.nan, np.inf, 1e30])
def test_build_rejects_bad_coordinates_without_building(index_kind, value):
    data = np.random.default_rng(3).normal(size=(80, 64)).astype(np.float32)
    bad_data = data.copy()
    bad_data[5, 3] = value
    if index_kind == "symqg":
        index = SymqgIndex(64, max_degree=32, ef_construction=40)
        with pytest.raises(ValueError):
            index.add(bad_data, num_threads=1)
    else:
        centroid = data.mean(axis=0, keepdims=True)
        ids = np.zeros(80, dtype=np.uint32)
        index = (
            IvfIndex(64, 1, nbits=4)
            if index_kind == "ivf"
            else HnswIndex(64, nbits=8, num_clusters=1)
        )
        bad_centroid = centroid.copy()
        bad_centroid[0, 0] = value
        with pytest.raises(ValueError):
            index.set_centroids(bad_centroid)
        index.set_centroids(centroid)
        with pytest.raises(ValueError):
            index.add(bad_data, cluster_ids=ids, num_threads=1)
    assert len(index) == 0


@pytest.mark.parametrize("model", ["ivf", "hnsw", "qgkmeans", "rabitqkmeans"])
def test_training_accepts_coordinates_at_the_index_bound(model):
    # At dim 64 the float32 bound rounds above the exact real bound.
    exact = np.sqrt(np.sqrt(np.float64(np.finfo(np.float32).max)) / (64.0 * 64))
    bound = np.float32(exact)
    assert np.float64(bound) > exact
    data = np.random.default_rng(5).normal(size=(400, 64)).astype(np.float32)
    data[5, 3] = bound
    data[6, 4] = -bound

    def fresh():
        if model == "ivf":
            return IvfIndex(64, 4, nbits=4)
        if model == "hnsw":
            return HnswIndex(64, nbits=4, num_clusters=4)
        return (QGKMeans if model == "qgkmeans" else RaBitQKMeans)(64, 40, niter=2)

    trained = fresh()
    if model in ("ivf", "hnsw"):
        trained.add(data, num_threads=1)  # the first add trains
        assert len(trained) == 400
    else:
        trained.train(data)
        trained.assign(data[5:7])

    data[5, 3] = np.nextafter(bound, np.float32(np.inf))
    message = "KMeans x exceeds the safe float32 coordinate range$"
    # Index train reaches the k-means check first; HNSW add checks before training.
    with pytest.raises(ValueError, match=message):
        if model in ("ivf", "hnsw"):
            fresh().train(data, num_threads=1)
        else:
            fresh().train(data)
    if model not in ("ivf", "hnsw"):
        with pytest.raises(ValueError, match=message):
            trained.assign(data[5:7])
