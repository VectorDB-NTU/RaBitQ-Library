# Benchmarks

For embedding the quantizer in another system, use the independent
[core C++ benchmark](core/README.md). It needs only core and reports per-repeat timings,
distance-estimate error and quantized full-scan recall. The workflows below benchmark
complete ANN/clustering systems. For dispatch, encoding, FastScan, sidecar loading, IVF add
and Python ID-conversion regression measurements, use the
[component hot-path benchmarks](hotpaths/README.md).

See the [benchmark overview](../docs/docs/benchmarks/bench.md) for datasets,
installation, measurement definitions, file locations, and reproduction options.
Results: [IVF](../docs/docs/benchmarks/ivf.md),
[graphs](../docs/docs/benchmarks/graphs.md), and
[k-means](../docs/docs/benchmarks/kmeans.md).

From the repository root, in a Python 3.13 environment, these commands install the
measured releases and run the workflow. Published results use RaBitQ-Library 0.10.1;
see the [recorded hardware and versions](../docs/docs/benchmarks/bench.md#hardware-and-software).
Keep measurements of different revisions in separate output directories.

```bash
python -m pip install -r benchmarks/requirements.txt -r docs/requirements.txt
python benchmarks/reproduce.py
```

For a subset or a command preview:

```bash
python benchmarks/reproduce.py --benchmarks ivf --datasets gist1m
python benchmarks/reproduce.py --datasets dbpedia --methods qgkmeans
python benchmarks/reproduce.py --dry-run
```
