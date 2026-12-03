"""The train / add / search workflow of SymqgIndex."""

import numpy as np
import pytest
from conftest import DIM, N_VECTORS
from rabitqlib import SymqgIndex


def saved_bytes(index, path):
    index.save(path)
    return path.read_bytes()


def test_constructor_options_are_keyword_only_with_defaults():
    with pytest.raises(TypeError, match="incompatible constructor arguments"):
        SymqgIndex(DIM, 32)
    index = SymqgIndex(DIM)
    assert (
        index.nbits,
        index.max_degree,
        index.ef_construction,
        index.init,
        index.metric,
    ) == (32, 32, 200, "pipnn", "l2")
    assert index.is_trained
    assert len(index) == 0


@pytest.mark.parametrize(
    "make,error,message",
    [
        (
            lambda: SymqgIndex(10),
            ValueError,
            "^Unsupported dimension for FhtBlockRotator$",
        ),
        (
            lambda: SymqgIndex(65537),
            ValueError,
            "^Unsupported dimension for FhtBlockRotator$",
        ),
        (lambda: SymqgIndex(DIM, nbits=0), ValueError, "^nbits must be 4, 8, or 32$"),
        (lambda: SymqgIndex(DIM, nbits=16), ValueError, "^nbits must be 4, 8, or 32$"),
        (
            lambda: SymqgIndex(DIM, max_degree=48),
            ValueError,
            "^max_degree must be a positive multiple of 32$",
        ),
        (
            lambda: SymqgIndex(DIM, ef_construction=0),
            ValueError,
            "^ef_construction must be positive and fit uint32$",
        ),
        (
            lambda: SymqgIndex(DIM, init="pippn"),
            ValueError,
            "^init must be 'random' or 'pipnn'$",
        ),
        (lambda: SymqgIndex(DIM, seed=-1), ValueError, "seed must be an integer in"),
        (lambda: SymqgIndex(DIM, seed=2**32), ValueError, r"\[0, 4294967295\]"),
    ],
)
def test_constructor_argument_errors(make, error, message):
    with pytest.raises(error, match=message):
        make()


def test_seed_is_drawn_once_and_reproduces_the_index(base_data, tmp_path):
    drawn = [SymqgIndex(DIM).seed for _ in range(4)]
    assert all(isinstance(seed, int) and 0 <= seed < 2**32 for seed in drawn)
    assert len(set(drawn)) > 1
    first = SymqgIndex(DIM, ef_construction=50)
    second = SymqgIndex(DIM, ef_construction=50, seed=first.seed)
    for index in (first, second):
        index.add(base_data, num_threads=1)
    assert saved_bytes(first, tmp_path / "a.index") == saved_bytes(
        second, tmp_path / "b.index"
    )


def test_train_only_checks_its_input(base_data):
    index = SymqgIndex(DIM)
    index.train(base_data)
    index.train(base_data, num_threads=1)
    index.train(base_data, num_threads=None)
    assert len(index) == 0
    bad = base_data.copy()
    bad[3, 3] = np.nan
    with pytest.raises(ValueError, match="^x must contain only finite values$"):
        index.train(bad)
    with pytest.raises(ValueError, match="x dimension does not match index dim"):
        index.train(base_data[:, :-1])
    with pytest.raises(ValueError, match="x must be a 2D NumPy array"):
        index.train(base_data[0])


@pytest.mark.parametrize("nbits", [4, 8, 32])
def test_add_builds_once_and_search_finds_the_vectors(nbits, base_data, tmp_path):
    index = SymqgIndex(DIM, nbits=nbits, ef_construction=60, seed=5)
    ids = index.add(base_data)
    assert ids.dtype == np.int64
    np.testing.assert_array_equal(ids, np.arange(N_VECTORS))
    assert len(index) == index.num_points == N_VECTORS
    ids, distances = index.search(base_data[:20], 1)
    assert np.mean(ids[:, 0] == np.arange(20)) >= 0.9
    message = "^SymqgIndex does not support incremental addition; create a new index and add all vectors at once$"
    with pytest.raises(RuntimeError, match=message):
        index.add(base_data[:40])
    assert len(index) == N_VECTORS
    index.save(tmp_path / "graph.index")
    loaded = SymqgIndex.load(tmp_path / "graph.index")
    assert loaded.nbits == nbits
    # Format-2 files record the seed and the construction settings.
    assert (loaded.seed, loaded.ef_construction, loaded.init) == (5, 60, "pipnn")
    assert loaded.is_trained
    with pytest.raises(RuntimeError, match=message):
        loaded.add(base_data)


def test_add_uses_the_constructor_settings(base_data, tmp_path):
    # The file records both settings, so compare what the graphs return, not bytes.
    found = {}
    for init, ef_construction in (("pipnn", 33), ("pipnn", 400), ("random", 33)):
        index = SymqgIndex(DIM, ef_construction=ef_construction, init=init, seed=9)
        index.add(base_data, num_threads=1)
        found[init, ef_construction] = index.search(base_data, 10, 10)[0]
        index.save(tmp_path / "graph.index")
        loaded = SymqgIndex.load(tmp_path / "graph.index")
        assert (loaded.ef_construction, loaded.init, loaded.seed) == (
            ef_construction,
            init,
            9,
        )
    assert not np.array_equal(found["pipnn", 33], found["pipnn", 400])
    assert not np.array_equal(found["pipnn", 33], found["random", 33])


def test_failed_add_leaves_the_index_empty(base_data):
    index = SymqgIndex(DIM, max_degree=32, ef_construction=60, seed=9)
    with pytest.raises(
        ValueError,
        match="^QuantizedGraph degree bound must be smaller than the number of points$",
    ):
        index.add(base_data[:32])
    assert len(index) == index.num_stored_points == 0
    # A later failure, raised after the graph object exists.
    bad = base_data.copy()
    bad[7, 1] = np.nan
    with pytest.raises(ValueError, match="finite"):
        index.add(bad)
    assert len(index) == index.num_stored_points == 0
    np.testing.assert_array_equal(index.add(base_data), np.arange(N_VECTORS))
    assert len(index) == N_VECTORS


def test_search_ef_defaults_to_max_of_k_and_64_and_is_raised_to_k(base_data):
    index = SymqgIndex(DIM, ef_construction=60, seed=5)
    index.add(base_data)
    queries = base_data[:10]
    for k, implied_ef in ((3, 64), (80, 80)):
        expected = index.search(queries, k, implied_ef)
        for actual in (index.search(queries, k), index.search(queries, k, None)):
            np.testing.assert_array_equal(actual[0], expected[0])
            np.testing.assert_array_equal(actual[1], expected[1])
    np.testing.assert_array_equal(
        index.search(queries, 5, 2)[0], index.search(queries, 5, 5)[0]
    )


def test_operations_before_add_raise(tmp_path, base_data):
    index = SymqgIndex(DIM)
    for operation, call in (
        ("search", lambda: index.search(base_data[:1], 1)),
        ("save", lambda: index.save(tmp_path / "empty.index")),
    ):
        with pytest.raises(
            RuntimeError,
            match=f"^SymqgIndex has no vectors; add them or load an index before {operation}$",
        ):
            call()
    assert not (tmp_path / "empty.index").exists()


def test_type_errors_list_only_the_public_constructor():
    with pytest.raises(TypeError) as error:
        SymqgIndex(DIM, nbits="four")
    assert "\n    1. " in str(error.value)
    assert "\n    2. " not in str(error.value)


def test_search_pads_k_beyond_the_points(base_data):
    index = SymqgIndex(DIM, ef_construction=60, seed=5)
    index.add(base_data[:40])
    ids, distances = index.search(base_data[:2], 45)
    assert np.isfinite(distances).sum(axis=1).tolist() == [40, 40]
    np.testing.assert_array_equal(np.sort(ids[0, :40]), np.arange(40))
    np.testing.assert_array_equal(ids[:, 40:], np.full((2, 5), -1))
    assert np.isinf(distances[:, 40:]).all()
