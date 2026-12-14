"""Installed packages retain the notices of the code they bundle."""

import sys
from pathlib import Path

import pytest


@pytest.mark.skipif(sys.platform != "linux", reason="Linux GNU OpenMP packaging")
def test_linux_package_includes_gnu_openmp_notices():
    import rabitqlib

    licenses = Path(rabitqlib.__file__).parent / "licenses"
    for filename, text in (
        ("GNU-OpenMP.txt", "GNU OpenMP runtime (libgomp)"),
        ("GPL-3.0.txt", "GNU GENERAL PUBLIC LICENSE"),
        ("GCC-Runtime-Library-Exception.txt", "GCC RUNTIME LIBRARY EXCEPTION"),
    ):
        assert text in (licenses / filename).read_text(encoding="utf-8")


def test_package_includes_hnswlib_license():
    # The extension compiles the vendored hnswlib, whose headers are not installed.
    import rabitqlib

    text = (Path(rabitqlib.__file__).parent / "licenses" / "hnswlib.txt").read_text(
        encoding="utf-8"
    )
    # The URL tells it apart from the package's own Apache-2.0 LICENSE.
    assert "nmslib/hnswlib" in text and "Apache License" in text
