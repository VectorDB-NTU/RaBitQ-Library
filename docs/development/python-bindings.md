# Change Python bindings

Part of the [development reference](../development.md); run commands from the
repository root in your activated
[project environment](../../.github/CONTRIBUTING.md#python-environment).

Shared NumPy and string conversion helpers live in `python_bindings/bindings_common.hpp`. Register
index-specific APIs in their own binding file and export public classes from
`python_bindings/__init__.py`. Validate rank, dimensionality, state, and parameter ranges before
entering the core. A binding over a class that implements the Python workflow in C++, such as
`IvfIndex`, `HnswIndex` or `SymqgIndex`, leaves the state checks and the removal-ID range to
that class, and for IVF the `reserve_cluster` cluster-ID range. It keeps the conversions and
shape checks, the `add` cluster-ID range and the `num_points` sign checked before narrowing, the
`k` range checked before allocating outputs, and checks whose messages name Python values such as
`None`.
Be deliberate about `py::array::forcecast`: it permits dtype/layout copies and
must not be used where callers expect in-place mutation or pointer identity.

C-contiguous NumPy storage is not necessarily aligned even to `alignof(T)`.
`ensure_2d_array` copies misaligned inputs into an aligned owner; one-dimensional
ID conversion uses packed reads in `checked_cluster_ids`, which validates cluster IDs
before narrowing them to owned PID storage, and in `copied_ids`, which makes an aligned
`Id` copy whose range the index checks. Reuse these helpers rather than directly
dereferencing a possibly misaligned typed pointer. Removal IDs are checked against
stored count, including removed records, rather than live count.

Resolve filesystem-path conversion callbacks (`__fspath__`) before acquiring
`IndexAccess` guards. Keep NumPy array conversion, including `__array__` callbacks,
inside the guard's lifetime so concurrent conflicting operations are rejected during
conversion. Acquire and destroy guards with the GIL held, release the GIL only inside
their lifetime, and keep converted owners alive until reacquisition.

Python wrappers use `IndexAccess` for concurrent reads and fail-fast exclusive updates.
Settings that Python changes through a returned reference, such as `cp`, take no guard: keep
them in the wrapper and copy them into the native index or the call's parameters with the GIL
and the write guard held before releasing the GIL.
Extract native pointers before releasing the GIL and keep search parameters local to
each call. C++ callers synchronize index mutations themselves.

Keep `python_bindings/__init__.pyi` (and `python_bindings/quant.pyi` for `rabitqlib.quant`)
and runtime docstrings synchronized with public
signatures, defaults and accepted inputs. For changes to Python API signatures,
type declarations or accepted-input contracts,
rebuild/install in the existing environment and run the
[editor and type checks](../../tests/README.md#python-editor-support):

```bash
python -m pytest tests/python/test_editor_support.py tests/python/test_quant_editor_support.py tests/test_mypy.py tests/test_pyright.py -q
```

These checks require the `test,typing` extras and Node 24 as described there.
The mypy and Pyright tests live outside `tests/python` and are not selected by a
plain `python -m pytest` run with the repository's default `testpaths`.

The stubs also generate the Python API reference: add new public `rabitqlib` names to a
page in `docs/docs/api/` and run
`python -m mkdocs build --strict --config-file docs/mkdocs.yml`.
