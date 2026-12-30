# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — tests of the opening of optional kernel libraries

"""A kernel library that is missing, damaged or built from other sources names the way out."""

from __future__ import annotations

import ctypes
from pathlib import Path

import pytest
from numpy.random import mtrand

from sc_neurocore.accel.native_kernel import NativeKernel, open_native_kernel


def _open(library: Path) -> NativeKernel:
    return open_native_kernel(library, "PyInit_mtrand", [], build="make the library")


def test_a_library_with_the_function_opens() -> None:
    """The extension module of ``ctypes`` is a shared library that every CPython on Linux has."""
    kernel = _open(Path(str(mtrand.__file__)))
    assert kernel.available
    assert kernel.absence == ""
    assert isinstance(kernel.library, ctypes.CDLL)
    function = kernel.require()
    assert function is kernel.function
    assert getattr(function, "restype", None) is ctypes.c_int64


def test_a_library_that_was_never_built_names_the_command(tmp_path: Path) -> None:
    """The command can be pasted: it starts in the folder of the library."""
    kernel = _open(tmp_path / "libkernel.so")
    assert not kernel.available
    assert kernel.library is None
    with pytest.raises(ImportError) as refusal:
        kernel.require()
    assert str(refusal.value) == (
        f"libkernel.so is not built. Run: cd {tmp_path} && make the library"
    )
    assert refusal.value.__cause__ is None


def test_a_damaged_library_is_told_from_a_missing_one(tmp_path: Path) -> None:
    """The loader's own error stays attached for whoever looks closer."""
    library = tmp_path / "libkernel.so"
    library.write_bytes(b"not a shared library")
    with pytest.raises(
        ImportError, match="^libkernel.so cannot be loaded on this host. Run: cd "
    ) as refusal:
        _open(library).require()
    assert isinstance(refusal.value.__cause__, OSError)


def test_a_library_without_the_function_was_built_from_other_sources() -> None:
    """A library of an older checkout opens, but the function is not in it."""
    kernel = open_native_kernel(
        Path(str(mtrand.__file__)), "kernel_of_another_release", [], build="make the library"
    )
    with pytest.raises(ImportError, match=" was built from other sources. Run: cd ") as refusal:
        kernel.require()
    assert isinstance(refusal.value.__cause__, AttributeError)
