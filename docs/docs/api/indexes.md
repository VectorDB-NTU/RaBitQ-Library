# Index classes

Every parameter, default and method of the index classes. For complete examples and
advice on choosing values, see [IVF-RaBitQ](../index/ivf.md),
[HNSW-RaBitQ](../index/hnsw.md) and [SymphonyQG](../index/qg.md); for input, threading
and file rules that all three share, see [shared contracts](../index/usage.md).

`ArrayLike` is anything NumPy can convert to an array, and `NDArray` is a NumPy array;
both names come from `numpy.typing`. Parameters shown as `int` also accept NumPy
integers.

::: rabitqlib.IvfIndex

::: rabitqlib.HnswIndex

::: rabitqlib.SymqgIndex

::: rabitqlib.VectorIndex

::: rabitqlib.FormatError
