#pragma once

// The vendored hnswlib under a namespace of the library's own, as Eigen in
// src/core/rotator.cpp and src/simd/matrix_kernels.hpp: a program that also uses
// upstream hnswlib, or compiles it with other ISA flags, defines the same inline and
// template functions in namespace hnswlib, and the linker could keep the program's
// copies for the library's calls. Include the vendored headers only through this file.
#define hnswlib rabitqlib_hnswlib
#include "rabitqlib/third/hnswlib/hnswlib.h"  // IWYU pragma: export
#undef hnswlib

namespace rabitqlib::ivf {
namespace hnswlib = ::rabitqlib_hnswlib;
}  // namespace rabitqlib::ivf
