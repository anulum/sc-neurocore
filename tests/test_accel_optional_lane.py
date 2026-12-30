# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — kernels that are opened on their first use
"""Open a library through a lane before it exists, once it exists and after it is gone again.

The library is the one of the ``ctypes`` package: it can be loaded wherever these tests run. What a
dispatcher makes of its lanes is tested in ``test_dispatcher_lanes.py``.
"""

from __future__ import annotations

import ctypes
import shutil
from collections.abc import Callable
from pathlib import Path

import pytest
from numpy.random import mtrand

from sc_neurocore.accel.native_kernel import open_native_kernel
from sc_neurocore.accel.optional_lane import OptionalLane


def _opener(library: Path, opened: list[Path]) -> Callable[[], Callable[..., int]]:
    """Return what opens a library and notes each time that it does."""

    def open_kernel() -> Callable[..., int]:
        opened.append(library)
        return open_native_kernel(
            library, "PyInit_mtrand", [], build="make", restype=ctypes.c_void_p
        ).require()

    return open_kernel


def test_a_library_is_opened_once_and_not_before_its_first_use(tmp_path: Path) -> None:
    """The kernel stays open when the file is gone."""
    library = Path(shutil.copy2(str(mtrand.__file__), tmp_path / "libkernel.so"))
    opened: list[Path] = []
    lane = OptionalLane("Go kernel library", _opener(library, opened))
    assert lane.opened is None
    assert opened == []
    kernel = lane.require()
    assert lane.opened is kernel
    library.unlink()
    assert lane.load() is True
    assert lane.require() is kernel
    assert opened == [library]


def test_a_library_that_is_built_later_is_found(tmp_path: Path) -> None:
    """A refusal is not remembered, so the running process gets the backend."""
    library = tmp_path / "libkernel.so"
    lane = OptionalLane("Go kernel library", _opener(library, []))
    assert lane.load() is False
    with pytest.raises(RuntimeError) as refusal:
        lane.require()
    assert str(refusal.value) == (
        f"Go kernel library is unavailable. libkernel.so is not built. Run: cd {tmp_path} && make"
    )
    assert isinstance(refusal.value.__cause__, ImportError)
    shutil.copy2(str(mtrand.__file__), library)
    assert lane.load() is True


def test_an_error_that_does_not_mean_absence_is_passed_on() -> None:
    """A fault inside the opener is no missing backend."""
    lane = OptionalLane("Go kernel library", lambda: 1 // 0)
    with pytest.raises(ZeroDivisionError):
        lane.load()
    with pytest.raises(ZeroDivisionError):
        lane.require()
