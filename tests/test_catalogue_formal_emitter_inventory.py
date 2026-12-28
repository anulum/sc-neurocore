# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Inventory and regeneration of the formal catalogue jobs

"""Verify catalogue job inventory, source generation and solver retention."""

from __future__ import annotations

from datetime import UTC, datetime
import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import sys
from types import ModuleType

import pytest

from tests.catalogue_formal_support import (
    _perfect_class_names,
    CATALOGUE,
    EMITTER,
    ROOT,
)
from tools.header_year import dated_text
from tools.host_limits import time_limit


@pytest.fixture(scope="module")
def emitter() -> ModuleType:
    """Load the emitter of this checkout.

    Returns
    -------
    ModuleType
        The module; only its tables are read here.
    """
    spec = importlib.util.spec_from_file_location("emit_catalogue_formal_inventory", EMITTER)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # Dataclass evaluation requires the module to be registered first.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def checkout(tmp_path: Path) -> Path:
    """Lay out a checkout whose formal catalogue the emitter may write.

    Parameters
    ----------
    tmp_path : Path
        The folder of this test.

    Returns
    -------
    Path
        The root of the checkout; its package is the one under test.
    """
    (tmp_path / "tools").mkdir()
    for tool in (EMITTER, ROOT / "tools/header_year.py"):
        shutil.copyfile(tool, tmp_path / "tools" / tool.name)
    (tmp_path / "src").symlink_to(ROOT / "src", target_is_directory=True)
    catalogue = tmp_path / CATALOGUE.relative_to(ROOT)
    catalogue.mkdir(parents=True)
    for name, content in _files(CATALOGUE).items():
        (catalogue / name).write_bytes(content)
    return tmp_path


def _files(catalogue: Path) -> dict[str, bytes]:
    """Read the files of a catalogue, without the working folders of formal jobs.

    Parameters
    ----------
    catalogue : Path
        The folder of the catalogue.

    Returns
    -------
    dict[str, bytes]
        The content of every file by its name.
    """
    return {path.name: path.read_bytes() for path in catalogue.iterdir() if path.is_file()}


def _emit(checkout: Path) -> dict[str, bytes]:
    """Run the emitter in a checkout and read the catalogue that it leaves.

    Parameters
    ----------
    checkout : Path
        The root of the checkout.

    Returns
    -------
    dict[str, bytes]
        The content of every file by its name.
    """
    subprocess.run(
        [sys.executable, str(checkout / "tools" / EMITTER.name)],
        cwd=checkout,
        env={**os.environ, "PYTHONPATH": str(checkout / "src")},
        check=True,
        capture_output=True,
        timeout=time_limit(300),
    )
    return _files(checkout / CATALOGUE.relative_to(ROOT))


def test_emitter_lists_every_perfect_model(emitter: ModuleType) -> None:
    """Every perfect class has a generated or explicit curated formal lane."""
    perfect = _perfect_class_names()
    mapped = set(emitter.CLASS_TO_SCHEMA) | set(emitter.CURATED_CLASS_TO_MODULE)
    missing = perfect - mapped
    assert not missing, f"perfect models missing from formal emitter: {sorted(missing)}"

    overlap = set(emitter.CLASS_TO_SCHEMA) & set(emitter.CURATED_CLASS_TO_MODULE)
    assert not overlap, f"classes cannot be both generated and curated: {sorted(overlap)}"


def test_catalogue_formal_inventory_matches_perfect_count(emitter: ModuleType) -> None:
    """Every perfect class has a job, and every job has its circuit and its harness."""
    sby_jobs = sorted(CATALOGUE.glob("*.sby"))
    assert len(sby_jobs) >= len(_perfect_class_names())
    committed_modules = {path.stem for path in sby_jobs}
    assert set(emitter.CURATED_CLASS_TO_MODULE.values()) <= committed_modules
    for sby in sby_jobs:
        module = sby.stem
        assert (CATALOGUE / f"{module}.v").is_file(), f"missing RTL for {module}"
        assert (CATALOGUE / f"{module}_formal.v").is_file(), f"missing harness for {module}"
        text = sby.read_text(encoding="utf-8")
        assert "mode bmc" in text or "mode prove" in text
        assert "smtbmc " in text


def test_mckean_uses_only_the_curated_q3232_formal_lane(emitter: ModuleType) -> None:
    """The source McKean identity must not acquire a competing generated core."""
    assert "McKeanNeuron" not in emitter.CLASS_TO_SCHEMA
    assert emitter.CURATED_CLASS_TO_MODULE["McKeanNeuron"] == "mckean"
    assert not list(CATALOGUE.glob("sc_mckeanneuron*"))
    for suffix in (".v", "_formal.v", ".sby"):
        assert (CATALOGUE / f"mckean{suffix}").is_file()
    assert "| McKeanNeuron |" not in (CATALOGUE / "INVENTORY.md").read_text(encoding="utf-8")


def test_catalogue_formal_rtl_is_equation_compiler_output(emitter: ModuleType) -> None:
    """Generic RTL is compiler output; curated RTL remains explicit and real."""
    for rtl in sorted(CATALOGUE.glob("sc_*.v")):
        if rtl.name.endswith("_formal.v"):
            continue
        text = rtl.read_text(encoding="utf-8")
        if rtl.stem in emitter.CURATED_FORMAL_MODULES:
            assert "output " in text
        else:
            assert "Auto-generated by SC-NeuroCore equation compiler" in text
            assert "spike_out" in text
        assert "module " in text


@pytest.mark.parametrize(
    ("schema", "parameter", "word"),
    [
        ("fitzhugh_rinzel", "MU", 7),
        ("hindmarsh_rose", "R", 66),
        ("pernarowski", "EPS2", 66),
    ],
)
def test_slow_dynamics_survive_formal_emission(
    emitter: ModuleType, schema: str, parameter: str, word: int
) -> None:
    """Keep the slow coefficient nonzero in each committed Q16.16 circuit."""
    assert emitter.PRECISION_BY_SCHEMA[schema] == (32, 16)
    rtl = (CATALOGUE / f"sc_{schema}.v").read_text(encoding="utf-8")
    expected = f"parameter signed [31:0] P_{parameter} = 32'sd{word}"
    assert expected in {line.strip().rstrip(",") for line in rtl.splitlines()}


def test_a_second_emission_changes_no_file(checkout: Path) -> None:
    """The committed sources, solvers, inventory and header years are what the emitter writes."""
    committed = _files(CATALOGUE)
    emitted = _emit(checkout)
    different = sorted(n for n in emitted.keys() | committed if emitted.get(n) != committed.get(n))
    assert not different, f"the catalogue differs from its emitter: {different}"


def test_a_missing_circuit_is_written_again_with_the_present_year(checkout: Path) -> None:
    """New circuit text names the year of its writing, and nothing else in it differs."""
    circuit = checkout / CATALOGUE.relative_to(ROOT) / "sc_wang_buzsaki.v"
    committed = circuit.read_text(encoding="utf-8")
    circuit.unlink()
    before = datetime.now(UTC).year
    written = _emit(checkout)[circuit.name].decode()
    years = {before, datetime.now(UTC).year}
    assert written in {dated_text(committed, year) for year in years}
