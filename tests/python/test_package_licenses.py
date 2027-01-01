"""Installed packages hold only their own files and the notices of the code they bundle."""

import importlib.metadata
import sys
from pathlib import Path

import pytest


def read_license(filename):
    import rabitqlib

    licenses = Path(rabitqlib.__file__).parent / "licenses"
    return (licenses / filename).read_text(encoding="utf-8")


@pytest.mark.skipif(sys.platform != "linux", reason="Linux GNU OpenMP packaging")
def test_linux_package_includes_gnu_openmp_notices():
    for filename, text in (
        ("GNU-OpenMP.txt", "GNU OpenMP runtime (libgomp)"),
        ("GPL-3.0.txt", "GNU GENERAL PUBLIC LICENSE"),
        ("GCC-Runtime-Library-Exception.txt", "GCC RUNTIME LIBRARY EXCEPTION"),
    ):
        assert text in read_license(filename)


@pytest.mark.parametrize(
    "filename, texts",
    [
        # The URL tells it apart from the package's own Apache-2.0 LICENSE.
        ("hnswlib.txt", ("nmslib/hnswlib", "Apache License")),
        ("faiss.txt", ("MIT License", "Copyright (c) Facebook, Inc.")),
        ("pybind11.txt", ("Copyright (c) 2016 Wenzel Jakob", "in binary form")),
        ("Eigen-COPYING.MPL2.txt", ("Mozilla Public License Version 2.0",)),
        ("Eigen-COPYING.BSD.txt", ("Intel Corporation", "Redistribution and use")),
        ("Eigen-COPYING.APACHE.txt", ("Apache License",)),
        # MPL-2.0 requires telling recipients of binaries where to get the source.
        ("Eigen-source.md", ("https://gitlab.com/libeigen/eigen/-/archive/",)),
    ],
)
def test_package_includes_notices_of_compiled_code(filename, texts):
    text = read_license(filename)
    for expected in texts:
        assert expected in text


def test_package_installs_no_files_outside_its_directories():
    # C++ headers, static libraries and CMake files would land directly in site-packages.
    files = importlib.metadata.files("rabitqlib")
    assert files is not None
    top_level = {
        "*.dist-info" if file.parts[0].endswith(".dist-info") else file.parts[0]
        for file in files
    }
    # auditwheel and delvewheel put bundled runtimes in rabitqlib.libs, delocate in
    # rabitqlib/.dylibs; packages installed from source have neither.
    assert top_level - {"rabitqlib.libs"} == {"rabitqlib", "*.dist-info"}
