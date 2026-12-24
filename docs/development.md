# Development reference

Start with [Contributing to RaBitQ](../.github/CONTRIBUTING.md) for setup and your first PR.
Read the sections relevant to your change; this reference is not a checklist to run in full.
Required checks by change type live in [AGENTS.md](../AGENTS.md#verification-by-change-type).
Run commands from the repository root in your activated
[project environment](../.github/CONTRIBUTING.md#python-environment), after installing
the [source-build prerequisites](../.github/CONTRIBUTING.md#setup-for-code-changes).
Refresh APT package lists with `sudo apt-get update` before installing tools.

## Overview

### Find the relevant workflow

| Task | Start here |
| --- | --- |
| Locate unfamiliar code | [Project and code map](development/architecture.md#project-and-code-map) |
| Set up development tools | [Compiler and tool versions](development/checks.md#compiler-and-tool-versions) |
| Format or lint changes | [C++](development/checks.md#c-formatting), [Python](development/checks.md#python-formatting-and-linting), [shell scripts](development/checks.md#shell-scripts), [static analysis](development/checks.md#static-analysis) |
| Change installed headers or fix an ISA check | [Implementation linkage](development/simd.md#implementation-linkage), [ISA symbol check](development/checks.md#isa-symbol-check), [consumer ISA probe](development/consumer-isa.md#consumer-isa-probe) |
| Change module boundaries or the stable API | [Module build boundaries](development/architecture.md#module-build-boundaries), [stable core API](development/architecture.md#stable-core-api-changes) |
| Change numerical kernels or layouts | [SIMD recipe](development/simd.md#add-or-change-a-simd-kernel), [quantization and packing](development/quantization.md#change-quantization-or-packing), [rotation and padded dimensions](development/quantization.md#rotation-and-padded-dimensions), [distance conventions](development/quantization.md#distance-conventions), [shared helpers](development/implementation.md#reuse-numerical-helpers-without-changing-contracts), [dispatch reference](development/simd.md#dispatch-conventions-and-coverage) |
| Change index or Python APIs | [Index API](development/indexes.md#change-an-index-api), [Python bindings and type checks](development/python-bindings.md#change-python-bindings) |
| Change HNSW insertion, search or removal | [HNSW insertion locks](development/indexes.md#hnsw-insertion-locks), [removal markers and search](development/indexes.md#removal-markers-and-search) |
| Change k-means | [Module build boundaries](development/architecture.md#module-build-boundaries), [kernel coverage](development/simd.md#kernel-coverage), [numerical names](development/naming.md#numerical-module-variable-names) |
| Change persistence or object state | [Persistence](development/indexes.md#change-persistence), [filesystem paths](development/indexes.md#filesystem-paths), [validation and ownership](development/implementation.md#validation-ownership-and-numerical-preparation), [exception safety](development/implementation.md#exception-safe-state-updates) |
| Check naming conventions | [Indexes](development/naming.md#index-variable-names), [numerical modules](development/naming.md#numerical-module-variable-names), [library-wide conventions](development/naming.md#library-wide-code-conventions) |
| Evaluate performance or prepare a release | [Performance and compatibility](development/performance.md#performance-and-compatibility), [downstream checks](development/performance.md#downstream-compatibility-validation) |

For the required checks by change type, see the
[verification matrix](../AGENTS.md#verification-by-change-type).
