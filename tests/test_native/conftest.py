# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — The compiled core engine and bridges beside it

"""Fixtures shared by the tests of the core-engine bridge and of the learning bridge."""

from __future__ import annotations

import os
import shutil
import subprocess
from collections.abc import Callable, Iterator
from itertools import count
from pathlib import Path
from types import ModuleType

import pytest
from core_engine_bridge_support import bridge_beside
from learning_bridge_support import LIBRARY, NATIVE, SOFTWARE_VARIABLE, forget, learning_beside

from sc_neurocore._native import core_engine_bridge


@pytest.fixture(scope="session")
def compiled_core_engine_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Return the installed core engine, or build it into a temporary folder.

    Parameters
    ----------
    tmp_path_factory : pytest.TempPathFactory
        Place for the build.

    Returns
    -------
    Path
        A real ``libcore_engine.so``.
    """
    installed = Path(core_engine_bridge.__file__).parent / "libcore_engine.so"
    if installed.exists():
        return installed
    cargo = shutil.which("cargo")
    manifest = Path(__file__).resolve().parents[2] / "crates" / "core_engine" / "Cargo.toml"
    if cargo is None or not manifest.exists():
        pytest.fail("neither prebuilt libcore_engine.so nor cargo toolchain is available")
    target = tmp_path_factory.mktemp("core_engine_target")
    command = [cargo, "build", "--offline", "--manifest-path", str(manifest)]
    completed = subprocess.run(
        [*command, "--target-dir", str(target)], capture_output=True, text=True, check=False
    )
    if completed.returncode != 0:
        pytest.fail(f"cargo build --offline failed:\n{completed.stdout}\n{completed.stderr}")
    built = target / "debug" / "libcore_engine.so"
    if not built.exists():
        pytest.fail(f"no shared library in {sorted(built.parent.glob('libcore_engine.*'))}")
    return built


@pytest.fixture
def native_bridge(tmp_path: Path, compiled_core_engine_path: Path) -> ModuleType:
    """Return a bridge that found the compiled core engine beside itself."""
    return bridge_beside(tmp_path / "with_engine", compiled_core_engine_path)


@pytest.fixture
def plain_bridge(tmp_path: Path) -> ModuleType:
    """Return a bridge that found no library beside itself."""
    return bridge_beside(tmp_path / "without_engine", None)


@pytest.fixture(scope="session")
def learning_library(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    """Return a copy of the compiled learning library, with a software graphics driver admitted.

    The library asks once in a process for a graphics adapter. The copy keeps its own answer, so
    neither an earlier test decides for these tests nor they for a later one.
    """
    installed = NATIVE / LIBRARY
    if not installed.is_file():
        pytest.fail(f"{installed} is missing: build crates/autonomous_learning and copy it there")
    named = os.environ.get(SOFTWARE_VARIABLE)
    os.environ[SOFTWARE_VARIABLE] = "1"
    yield Path(shutil.copy(installed, tmp_path_factory.mktemp("learning_library")))
    if named is None:
        del os.environ[SOFTWARE_VARIABLE]
    else:
        os.environ[SOFTWARE_VARIABLE] = named


@pytest.fixture
def learning_with(tmp_path: Path) -> Iterator[Callable[[Path | None], ModuleType]]:
    """Return a function that imports the learning bridge beside a library or beside none."""
    bridges: list[ModuleType] = []
    numbers = count()

    def beside(library: Path | None) -> ModuleType:
        """Import the bridge in a folder of its own."""
        bridges.append(learning_beside(tmp_path / f"bridge_{next(numbers)}", library))
        return bridges[-1]

    yield beside
    for bridge in bridges:
        forget(bridge)


@pytest.fixture
def learning(
    learning_with: Callable[[Path | None], ModuleType], learning_library: Path
) -> ModuleType:
    """Return a learning bridge of its own beside the compiled library."""
    return learning_with(learning_library)
