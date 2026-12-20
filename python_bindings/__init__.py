"""Public Python interfaces for RaBitQ indexes and clustering.

Array shapes and numeric ranges are documented runtime constraints.

The installed ``rabitqlib`` package loads its compiled ``._rabitqlib`` extension
and adds the clustering wrappers. Import public classes from ``rabitqlib``.
"""

from typing import Protocol as _Protocol

from ._rabitqlib import (
    FormatError,
    HnswIndex,
    IvfIndex,
    KMeansIterationStats,
    QGEMeansParameters,
    QGKMeansParameters,
    RaBitQKMeansParameters,
    SymqgIndex,
    _QGEMeans,
    _QGKMeans,
    _RaBitQKMeans,
)
from ._rabitqlib import (
    __version__ as __version__,
)


class VectorIndex(_Protocol):
    """The members that IvfIndex, HnswIndex and SymqgIndex share, as a static type.

    Annotate code that accepts any of the three index classes with VectorIndex. The
    classes match it by their members; they do not inherit from it, and isinstance
    does not accept it. Search breadth (nprobe or ef_search), training parameters and
    load differ between the classes and are not part of it.

    Examples
    --------
    >>> import numpy as np
    >>> from rabitqlib import IvfIndex, VectorIndex
    >>> def fill(index: VectorIndex, data: np.ndarray) -> int:
    ...     index.add(data, num_threads=1)
    ...     return len(index)
    >>> data = np.random.default_rng(42).normal(size=(64, 64)).astype(np.float32)
    >>> fill(IvfIndex(64, 2), data)
    64
    """

    def __len__(self) -> int: ...

    @property
    def dim(self) -> int: ...

    @property
    def num_points(self) -> int: ...

    @property
    def num_stored_points(self) -> int: ...

    @property
    def is_trained(self) -> bool: ...

    @property
    def metric(self) -> str: ...

    @property
    def nbits(self) -> int: ...

    @property
    def seed(self) -> int | None: ...

    def train(self, x, *, num_threads=None) -> None: ...

    def add(self, data, *, num_threads=None): ...

    def search(self, queries, k, *, num_threads=None): ...

    def save(self, path) -> None: ...


class _KMeans:
    """Shared result handling for the clustering methods."""

    def __init__(self, d, k, **kwargs):
        self.d = int(d)
        self.k = int(k)
        self.cp = self._parameters_type()
        for name, value in kwargs.items():
            try:
                getattr(self.cp, name)
            except AttributeError:
                raise AttributeError(
                    f"{type(self).__name__}() got an unexpected keyword argument "
                    f"{name!r}"
                ) from None
            try:
                setattr(self.cp, name, value)
            except TypeError as error:
                raise TypeError(
                    f"{type(self).__name__}() could not convert parameter {name!r} "
                    f"from {type(value).__name__}"
                ) from error
        self._impl = None

    def __repr__(self):
        """Return a one-line summary of the class name and its clustering parameters."""
        parts = [f"d={self.d}", f"k={self.k}", f"niter={self.cp.niter}"]
        if hasattr(self.cp, "spherical"):  # QGEMeans has no spherical option
            parts.append(f"spherical={self.cp.spherical}")
        parts.append(f"seed={self.cp.seed}")
        return f"{type(self).__name__}({', '.join(parts)})"

    def train(self, x):
        """Train centroids and retain the final assignments.

        Parameters
        ----------
        x : array_like of float, shape (n, d)
            Vectors in the original, unpadded coordinates. Converted to contiguous
            float32; a copy may be made.

        Returns
        -------
        objective : float
            Last pre-update objective, over the sample when training sampled the
            input. This can differ from final_obj, which uses all vectors, returned
            assignments and final centroids.

        Notes
        -----
        A failed fit preserves the last successful results. Returned arrays are
        copies.
        """
        implementation = self._implementation_type(self.d, self.k, self.cp)
        objective = implementation.train(x)
        self._impl = implementation
        return objective

    def assign(self, x):
        """Assign vectors to the trained centroids.

        Parameters
        ----------
        x : array_like of float, shape (m, d)
            Vectors in the original, unpadded coordinates, with finite
            coordinates in the range accepted by train; m may be 0. Converted to
            contiguous float32; a copy may be made.

        Returns
        -------
        assignments : ndarray of uint32, shape (m,)
            Centroid IDs.
        distances : ndarray of float32, shape (m,)
            Distances to the assigned centroids, as in the distances property.

        Raises
        ------
        RuntimeError
            If no train call has succeeded.

        Notes
        -----
        Uses final_assignment and the other parameters of the last successful
        train call, but no labels or search hints from it, so each vector's
        result is independent of the other vectors in x. RaBitQKMeans encodes
        vectors around the training center. Approximate QGKMeans builds a
        centroid graph on first use and reuses it in later calls. For the
        training vectors, the result reproduces assignments and distances with
        Exact final assignment, with RaBitQKMeans, or when training sampled the
        input; unsampled approximate QGKMeans training uses search hints.
        """
        if self._impl is None:
            raise RuntimeError(f"{type(self).__name__} has not been trained")
        return self._impl.assign(x)

    @property
    def centroids(self):
        """Final centroids, float32 array of shape (k, d), or None before training."""
        return None if self._impl is None else self._impl.centroids

    @property
    def assignments(self):
        """Final centroid IDs, uint32 array of shape (n,), or None before training."""
        return None if self._impl is None else self._impl.assignments

    @property
    def distances(self):
        """Final assignment distances for all n vectors, float32 array of shape (n,), or None before training."""
        return None if self._impl is None else self._impl.distances

    @property
    def obj(self):
        """Pre-update objectives over the vectors used for iterations, float64 array of shape (iterations,), or None before training."""
        return None if self._impl is None else self._impl.obj

    @property
    def final_obj(self):
        """Objective for the final assignments of all n vectors, or None before training."""
        return None if self._impl is None else self._impl.final_obj

    @property
    def iteration_stats(self):
        """Per-iteration statistics over the vectors used for iterations, or None before training."""
        return None if self._impl is None else self._impl.iteration_stats


class QGKMeans(_KMeans):
    """Cluster vectors using SymphonyQG graph assignment.

    Parameters
    ----------
    d : int
        Original vector dimension, from 64 through 65536.
    k : int
        Number of centroids; greater than max_degree and no more than the
        number of training vectors.
    niter : int, optional
        Maximum number of clustering iterations. Default is 25.
    verbose : bool, optional
        Print training progress when True. Default is False.
    spherical : bool, optional
        Normalize centroids after each update and use inner-product assignment.
        Normalize input vectors yourself for cosine clustering. Default is
        False.
    seed : int, optional
        Random seed. Default is 42.
    min_points_per_centroid : int, optional
        Warn below this many training vectors per centroid. Default is 39.
    max_points_per_centroid : int, optional
        When positive, train on a random sample of k * max_points_per_centroid
        vectors if there are more, then assign all vectors. Default is 0, which
        trains on all vectors; Faiss uses 256.
    early_stop_threshold : float, optional
        Stop when the absolute relative objective change is at most this
        threshold. Default is 0.0.
    num_threads : int, optional
        Worker count; 0 selects the available CPU count,
        capped by OMP_NUM_THREADS. Default is 0.
    final_assignment : {'approximate', 'exact'}, optional
        'approximate' uses the training assignment method; 'exact' uses exhaustive
        assignment against final centroids. Default is 'approximate'.
    max_degree : int, optional
        Centroid graph degree; a positive multiple of 32. Default is 32.
    ef_construction : int, optional
        Positive centroid-graph construction search breadth. Default is 240.
    ef_search : int, optional
        Positive centroid-graph assignment search breadth. Default is 16.
    graph_build_iterations : int, optional
        Positive number of graph-building passes after initialization. Default
        is 1.
    nbits : int, optional
        Centroid storage: 32 for raw float32, or 4 or 8 for RaBitQ. Default is
        32.

    Notes
    -----
    Training results are None until the first successful train call. Set cp
    fields before training to customize subsequent runs. A failed train
    preserves previous results.

    When max_points_per_centroid is positive and n exceeds
    k * max_points_per_centroid, initialization and iterations use a random
    sample chosen by seed. obj and iteration_stats then describe the sample,
    while assignments, distances and final_obj cover all n vectors, so the two
    kinds of objective are not directly comparable.
    """

    _parameters_type = QGKMeansParameters
    _implementation_type = _QGKMeans


class QGEMeans(_KMeans):
    """Cluster vectors with mini-batch e-means and SymphonyQG graph assignment.

    Parameters
    ----------
    d : int
        Original vector dimension, from 64 through 65536.
    k : int
        Number of centroids; greater than max_degree and no more than the
        number of training vectors.
    niter : int, optional
        Number of clustering iterations, each one pass over the training
        vectors. Default is 8.
    batch_size : int, optional
        Vectors per mini-batch, capped at the number of training vectors; 0
        selects the e-means batch-size law. Default is 0.
    verbose : bool, optional
        Print training progress when True. Default is False.
    seed : int, optional
        Random seed. Default is 42.
    num_threads : int, optional
        Worker count; 0 selects the available CPU count,
        capped by OMP_NUM_THREADS. Default is 0.
    final_assignment : {'approximate', 'exact'}, optional
        'approximate' assigns through a centroid graph over the final
        centroids; 'exact' uses exhaustive assignment against them. Default is
        'approximate'.
    max_degree : int, optional
        Centroid graph degree; a positive multiple of 32. Default is 32.
    ef_construction : int, optional
        Positive centroid-graph construction search breadth. Default is 240.
    ef_search : int, optional
        Centroid-graph assignment search breadth, at least 2. Default is 16.
    graph_build_iterations : int, optional
        Positive number of graph-building passes after initialization. Default
        is 1.
    max_rebuild_gap : int, optional
        Largest number of mini-batches between centroid-graph rebuilds, at
        least 1; 1 rebuilds before every mini-batch. Default is 1.

    Notes
    -----
    Each iteration visits the vectors in a seeded random order, in mini-batches.
    Before every mini-batch a SymphonyQG graph is rebuilt over the current
    centroids and searched for each vector's nearest centroid. With
    max_rebuild_gap above 1, rebuilds after the first quarter of the run are
    spaced up to that many mini-batches apart; in between, the graph keeps its
    edges and moves its vertices to the current centroids, and a due revival
    waits for the mini-batch before the next rebuild, or the last one;
    several may run as one. Centroids then
    take the e-means mass-weighted step, and centroids that cost little to remove
    periodically split the centroids with the longest axes. The step size follows the
    e-means law and a cosine schedule, and the last iteration's means become the
    final centroids. train then assigns all vectors to them.

    Training results are None until the first successful train call. Set cp
    fields before training to customize subsequent runs. A failed train
    preserves previous results.

    Examples
    --------
    >>> import numpy as np
    >>> from rabitqlib import QGEMeans
    >>> x = np.random.default_rng(42).normal(size=(256, 64)).astype(np.float32)
    >>> model = QGEMeans(64, 40, niter=2, ef_construction=40, num_threads=1)
    >>> objective = model.train(x)
    >>> model.centroids.shape
    (40, 64)
    """

    _parameters_type = QGEMeansParameters
    _implementation_type = _QGEMeans

    def train(self, x):
        """Train centroids and retain the final assignments.

        Parameters
        ----------
        x : array_like of float, shape (n, d)
            Vectors in the original, unpadded coordinates, with n >= k.
            Converted to contiguous float32; a copy may be made.

        Returns
        -------
        objective : float
            Sum of the mini-batch assignment distances in the last iteration, each
            measured before that batch's update. This can differ from
            final_obj, which uses the returned assignments and final centroids.

        Notes
        -----
        A failed fit preserves the last successful results. Returned arrays are
        copies.
        """
        return super().train(x)

    def assign(self, x):
        """Assign vectors to the trained centroids.

        Parameters
        ----------
        x : array_like of float, shape (m, d)
            Vectors in the original, unpadded coordinates, with finite
            coordinates in the range accepted by train; m may be 0. Converted to
            contiguous float32; a copy may be made.

        Returns
        -------
        assignments : ndarray of uint32, shape (m,)
            Centroid IDs.
        distances : ndarray of float32, shape (m,)
            Distances to the assigned centroids, as in the distances property.

        Raises
        ------
        RuntimeError
            If no train call has succeeded.

        Notes
        -----
        Uses final_assignment and the other parameters of the last successful
        train call, so each vector's result is independent of the other vectors
        in x. Approximate assignment builds a centroid graph on first use and
        reuses it in later calls. For the training vectors, the result
        reproduces assignments and distances in both modes.
        """
        return super().assign(x)

    @property
    def obj(self):
        """Per-iteration sums of mini-batch assignment distances, float64 array of shape (niter,), or None before training."""
        return super().obj

    @property
    def iteration_stats(self):
        """Per-iteration statistics, or None before training: obj sums the mini-batch assignment distances, shift is the squared centroid displacement over the iteration and nsplit counts revived centroids; with max_rebuild_gap above 1 a waiting revival is counted in the iteration that runs it."""
        return super().iteration_stats


class RaBitQKMeans(_KMeans):
    """Cluster vectors using flat RaBitQ assignment.

    Parameters
    ----------
    d : int
        Original vector dimension, from 64 through 65536.
    k : int
        Number of centroids, between 1 and the number of training vectors.
    niter : int, optional
        Maximum number of clustering iterations. Default is 25.
    verbose : bool, optional
        Print training progress when True. Default is False.
    spherical : bool, optional
        Normalize centroids after each update and use inner-product assignment.
        Normalize input vectors yourself for cosine clustering. Default is
        False.
    seed : int, optional
        Random seed. Default is 42.
    min_points_per_centroid : int, optional
        Warn below this many training vectors per centroid. Default is 39.
    max_points_per_centroid : int, optional
        When positive, train on a random sample of k * max_points_per_centroid
        vectors if there are more, then assign all vectors. Default is 0, which
        trains on all vectors; Faiss uses 256.
    early_stop_threshold : float, optional
        Stop when the absolute relative objective change is at most this
        threshold. Default is 0.0.
    num_threads : int, optional
        Worker count; 0 selects the available CPU count,
        capped by OMP_NUM_THREADS. Default is 0.
    final_assignment : {'approximate', 'exact'}, optional
        'approximate' uses the training assignment method; 'exact' uses exhaustive
        assignment against final centroids. Default is 'approximate'.

    Notes
    -----
    Training results are None until the first successful train call. Set cp
    fields before training to customize subsequent runs. A failed train
    preserves previous results.

    When max_points_per_centroid is positive and n exceeds
    k * max_points_per_centroid, initialization and iterations use a random
    sample chosen by seed. obj and iteration_stats then describe the sample,
    while assignments, distances and final_obj cover all n vectors, so the two
    kinds of objective are not directly comparable.

    Examples
    --------
    >>> import numpy as np
    >>> from rabitqlib import RaBitQKMeans
    >>> x = np.random.default_rng(42).normal(size=(64, 64)).astype(np.float32)
    >>> model = RaBitQKMeans(64, 2, niter=2, num_threads=1)
    >>> objective = model.train(x)
    >>> model.centroids.shape
    (2, 64)
    """

    _parameters_type = RaBitQKMeansParameters
    _implementation_type = _RaBitQKMeans


__all__ = [
    "FormatError",
    "HnswIndex",
    "IvfIndex",
    "KMeansIterationStats",
    "QGEMeans",
    "QGEMeansParameters",
    "QGKMeans",
    "QGKMeansParameters",
    "RaBitQKMeans",
    "RaBitQKMeansParameters",
    "SymqgIndex",
    "VectorIndex",
]
