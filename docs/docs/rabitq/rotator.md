# Random rotation
Random rotation is the preprocessing step used by RaBitQ's distance estimators.
Apply the same sampled transformation to data, centroids and queries.
RaBitQ Library provides FHT/block rotation (the default since 0.10), the earlier
FHT/Kac rotation, and a dense random orthogonal transformation.

The FHT rotations are efficient structured approximations to a
random orthogonal rotation. [SymphonyQG, Section 3.1.4](https://dl.acm.org/doi/abs/10.1145/3709730)
describes using a Fast Hadamard-based Fast Johnson–Lindenstrauss Transform to
reduce rotation work from $O(D^2)$ to $O(D\log D)$. This library combines
Hadamard transforms and random sign flips with the mixing steps described below.
The transforms preserve norms; their sampling distribution approximates the
uniform random rotation used in the RaBitQ analysis.

The FHT rotators support `float` and accept input dimensions from 64 through 65,536 inclusive. They pad to a multiple of 32 and use AVX or NEON kernels
for power-of-two blocks through `2^16`. Allocate the
output using `rotator->size()`, which can exceed the input dimension.

RaBitQKMeans, QGKMeans, SymphonyQG, IVF-RaBitQ, and HNSW-RaBitQ also use multiples of 32
for all their supported bit widths.
Index loading preserves the rotation and padded domain used when the index was
built: indexes saved before 0.10 keep their FHT/Kac rotation.
Reducing the padded dimension changes the sampled rotation and quantization even
with the same seed. Newly built indexes can therefore have different recall and
latency; smaller padding does not guarantee faster search or unchanged accuracy.
When restoring standalone rotator state saved without a blob, pass its original
type and padded dimension to `choose_rotator` before loading it: state saved before
0.10 is FHT/Kac, and earlier releases padded to multiples of 64. The saved sign bytes
do not contain this metadata. FHT/Kac state with `padded_dim` above `2 * trunc_dim`
(see below) cannot be restored this way, because `choose_rotator` refuses to create such
a rotator, and no public C++ function restores it: only the internal
`rotator_impl::FhtKacRotator(dim, padded_dim, rotator_impl::AllocateOnly{})` followed by
`load` does. Index files and `rabitqlib.quant` store blobs, which load whatever the padding.

The rotation interfaces are in `rabitqlib/core/rotator.hpp`.
A rotator reports its `type()`, its input dimension `dim()` and its output dimension
`padded_dim()`, which `size()` also returns. `rabitqlib::supported_dim(type, dim)` tells
whether a rotation type accepts an input dimension. Only the library implements
`Rotator`: its constructors are private, so a class derived from it cannot be
constructed, and the rotators in `rabitqlib::rotator_impl` are `final`, so deriving from
them does not compile. `Rotator<double>` exists for the matrix rotation.

### Example

```cpp
#include <memory>
#include <vector>
#include "rabitqlib/core/rotator.hpp"

int main() {
    const size_t dim = 769;  // deliberately not a multiple of 32
    std::unique_ptr<rabitqlib::Rotator<float>> rotator(
        rabitqlib::choose_rotator<float>(dim, rabitqlib::RotatorType::FhtBlockRotator)
    );
    std::vector<float> x(dim, 1.0F);
    std::vector<float> x_prime(rotator->size());  // 800 elements
    rotator->rotate(x.data(), x_prime.data());
}
```

`choose_rotator` returns an owning pointer; wrap it in `std::unique_ptr`.
Use the same rotator for data, centroids, and queries. Pass `rotator->size()`
to quantization and estimation routines that operate on rotated vectors.

For a random orthogonal transformation, select `RotatorType::MatrixRotator`.
It supports `float` and `double` and keeps the input dimension by default. Pass a
padded dimension explicitly if subsequent packed-code operations require a multiple
of 32. Stored space and per-vector work are proportional to `dim * padded_dim`
(quadratic when both dimensions are equal).
Constructing the random matrix also performs QR factorization. The `seed` argument
of `choose_rotator` seeds every rotator. FHT signs come from a fixed mapping of
`std::mt19937` output, so a seed gives the same rotation on every platform and
standard library. A seeded MatrixRotator is reproducible only with the same standard
library and build, because `std::normal_distribution` and QR rounding differ between
them. Save and restore the actual rotator state rather than relying on a seed to
recreate a matrix rotation.

### Save and restore

`save(char*)` and `load(const char*)` take a pointer to `dump_bytes()` bytes of rotation
state, not a file name. Continuing the first example:

```cpp
    std::vector<char> state(rotator->dump_bytes());
    rotator->save(state.data());

    // Create a rotator of the same type and dimensions, then load the saved state.
    std::unique_ptr<rabitqlib::Rotator<float>> restored(rabitqlib::choose_rotator<float>(
        rotator->dim(), rotator->type(), rotator->padded_dim()
    ));
    restored->load(state.data());
```

The state does not record the type or the dimensions, and `load` cannot check them, so
store `type()`, `dim()` and `padded_dim()` with it, and for a matrix rotator whether it
holds `float` or `double`.

## Kernels
On x86-64, transforms use the shared AVX intrinsics in `src/simd/fht_kernels.hpp`
within the AVX2 or AVX-512 backend selected at runtime. GCC, Clang, and MSVC
use the same implementation without inline assembly or MASM. ARM64 uses
NEON kernels in `src/simd/rotator_neon.cpp`; a portable scalar implementation
is also available. The backends preserve the FFHT butterfly order,
normalization, sign-flip passes, and saved rotation state, so a rotation is
bit-identical on every backend. [The format specification](https://github.com/VectorDB-NTU/RaBitQ-Library/blob/main/docs/formats.md#fht-rotations)
gives both FHT constructions exactly.

## FHT/block (default)
This rotation samples 3 sequences of random signs. It splits the padded
dimension into its power-of-two blocks, largest first: 768 into 512 and 256,
and 960 into 512, 256, 128 and 64. Each of three rounds:

1. Flips the coordinates with the round's sequence of random signs.
2. Applies a normalized FFHT to every block.
3. Except after the last round, permutes the coordinates by a fixed stride
   coprime to the padded dimension, which spreads every block over all blocks.

Every coordinate passes through a transform in every round, whatever the padded
dimension. When the padded dimension is a power of two, there is one block.
The permutation needs a second buffer of `padded_dim` floats: each thread allocates
it on its first rotation (and again for a larger padded dimension) and keeps it.

| Space Consumption | Time Complexity |
| ----------------- | --------------- |
| $3D$ binary values ($3D$ bits) | $O(D\log D)$ |

## FFHT + Kac’s walk (FHT/Kac)

This method is a combination of the well-known Fast Johnson-Lindenstrauss Transformation algorithms based on [Fast Hadamard Transform](https://www.cs.princeton.edu/~chazelle/pubs/FJLT-sicomp09.pdf) and ideas in [Kac’s Walk](https://projecteuclid.org/journals/annals-of-applied-probability/volume-27/issue-1/Kacs-walk-on-n-sphere-mixes-in-nlog-n-steps/10.1214/16-AAP1214.full).
It first samples 4 sequences of random signs (i.e., Rademacher random variables).
Let `trunc_dim` be the largest power of two not exceeding the original input
dimension (`dim`), and `padded_dim` the working dimension.

When `trunc_dim == padded_dim`, each of the four rounds only flips signs and
applies normalized FFHT to the whole vector; no Givens/Kac step is performed.
Otherwise, each round performs the following steps:

1. Flip its coordinates with the $i$-th sequence of sampled random signs.
2. Apply normalized FFHT on the first/last `trunc_dim` coordinates (alternately) of the padded vector.
3. Apply Givens rotation with a fixed angle $\theta = \frac{\pi}{4}$ to the 1st and the 2nd halves of coordinates.

| Space Consumption | Time Complexity |
| ----------------- | --------------- |
| $4D$ binary values ($4D$ bits) | $O(D\log D)$ |

When `trunc_dim` is below three quarters of `padded_dim` (for example at 768, 960
or 1536 dimensions), the two windows and the fixed pairing leave a band of input
coordinates that each keep one path through the Kac steps that misses every
transform: each such input ends with two fixed spikes of magnitude 1/4, at its own
position and `padded_dim / 2` below it. On typical dense embeddings this does not measurably change
RaBitQ's estimates, but data whose variance concentrates on a few such coordinates
gets noisier estimates than under a random rotation. FHT/block has no such band.
A new FHT/Kac rotator requires `padded_dim` at most `2 * trunc_dim`, since larger
padding leaves coordinates untransformed; rotators saved with larger padding still load
from their blob.

This implementation is based on the [FFHT library](https://github.com/FALCONN-LIB/FFHT) developed by Alexandr Andoni, Piotr Indyk, Thijs Laarhoven, Ilya Razenshteyn and Ludwig Schmidt.

## Random orthogonal transformation
This method samples a Gaussian matrix and orthogonalizes it with QR decomposition.
Each column of the orthogonal factor takes the sign of the matching diagonal entry
of the triangular factor, which makes the transform Haar distributed, that is,
uniform over orthogonal matrices ([Mezzadri, 2007](https://arxiv.org/abs/math-ph/0609050), Section 5).
It then multiplies each vector by the stored transform. The table describes stored
space and per-vector rotation work when input and output dimensions are both $D$;
QR construction is separate setup work.

| Space Consumption | Time Complexity |
| ----------------- | --------------- |
| $D^2$ floating-point numbers | $O(D^2)$ |
