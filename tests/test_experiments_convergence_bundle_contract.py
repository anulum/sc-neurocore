# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Layer models, repetition code and circuit

"""The layers, the code and the circuit give values that are known in advance."""

from __future__ import annotations

import logging
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from sc_neurocore.adapters.holonomic.l8_cosm import L8_HolonomicParameters
from sc_neurocore.exceptions import SCCompilerError
from sc_neurocore.experiments import demonstration_convergence
from sc_neurocore.experiments.demonstration_convergence import (
    METRICS,
    advance_layers,
    main,
    protected_share,
    run_demonstration,
)


def test_one_step_of_the_layers() -> None:
    """Three layers have a first step that does not depend on random numbers."""
    metrics, bits = advance_layers()
    assert list(metrics) == list(METRICS)
    # The pump is empty, so the coherence loses 0.5 + 0.05 / log10(100) of itself per second.
    assert metrics["l1_coherence"] == pytest.approx(0.95 * (1.0 - 0.1 * 0.525))
    assert metrics["l5_self_soliton"] == pytest.approx(0.05 * 0.5)
    turned = np.exp(0.1j * np.asarray(L8_HolonomicParameters(n_pulsars=12).pulsar_omegas))
    assert metrics["l8_cosmic_lock"] == pytest.approx(abs(turned.mean()), rel=1e-5)
    assert bits.shape == (10, 1024)
    assert bits.mean() == pytest.approx(metrics["l1_coherence"], abs=0.012)


@pytest.mark.parametrize(
    ("probability", "share"), [(0.0, 0.0), (0.1, 0.028), (0.3, 0.216), (1.0, 1.0)]
)
def test_the_code_corrects_single_flips(probability: float, share: float) -> None:
    """Two or three flips of three copies make a wrong bit: 3 p**2 - 2 p**3."""
    bits = np.random.default_rng(1).integers(0, 2, (10, 4096), dtype=np.uint8)
    shape, wrong = protected_share(bits, probability, seed=2)
    assert shape == (10, 3, 4096)
    assert wrong == pytest.approx(share, abs=4 * (share * (1.0 - share) / bits.size) ** 0.5)


def test_the_bundle_has_the_circuit(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """The mode ``bundle`` writes the MLIR text and a manifest, and runs no tool."""
    result = run_demonstration(
        hardware_mode="bundle",
        work_dir=str(tmp_path / "compiler"),
        bundle_dir=str(tmp_path / "bundle"),
    )
    assert result["mlir_node_count"] == 1
    assert result["qec_physical_shape"] == (10, 3, 1024)
    assert result["qec_wrong_share"] == pytest.approx(0.028, abs=0.0066)
    hardware = result["hardware"]
    assert isinstance(hardware, dict)
    assert (hardware["mode"], hardware["verilog_path"]) == ("bundle", None)
    assert hardware["bundle"]["module_name"] == "director_top"
    assert sorted(path.name for path in tmp_path.rglob("*")) == [
        "bundle",
        "director_top.mlir",
        "mlir_bundle_manifest.json",
    ]
    text = (tmp_path / "bundle" / "director_top.mlir").read_text(encoding="utf-8")
    assert "hw.module @director_top" in text
    lines = capsys.readouterr().out.splitlines()
    assert [line[:3] for line in lines] == ["[1]", "[2]", "[3]"]
    assert lines[2] == "[3] Shift register: bundle written"


def test_a_missing_tool_is_named(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Without ``circt-opt`` one mode is refused and the other writes the bundle."""
    folders = {"work_dir": str(tmp_path / "compiler"), "bundle_dir": str(tmp_path / "bundle")}
    with pytest.raises(SCCompilerError, match="circt-opt"):
        run_demonstration(
            hardware_mode="require_verilog", tool_search_path=str(tmp_path), **folders
        )
    assert not (tmp_path / "bundle").exists()
    capsys.readouterr()
    hardware = run_demonstration(hardware_mode="auto", tool_search_path=str(tmp_path), **folders)[
        "hardware"
    ]
    assert isinstance(hardware, dict)
    assert hardware["mode"] == "bundle"
    reason = capsys.readouterr().out.splitlines()[2]
    assert reason.startswith("[3] No Verilog: circt-opt --export-verilog failed; ")
    assert reason.endswith(" Cause: FileNotFoundError('circt-opt')")


@pytest.mark.skipif(shutil.which("circt-opt") is None, reason="circt-opt not installed")
def test_the_tool_writes_verilog(tmp_path: Path) -> None:
    """With ``circt-opt`` the shift register is an instance in a Verilog module."""
    main(["--output", str(tmp_path), "--hardware", "require_verilog"])
    text = (tmp_path / "director_top.v").read_text(encoding="utf-8")
    assert "module director_top(" in text
    assert "sc_lfsr" in text
    assert not (tmp_path / "mlir_bundle").exists()


def test_the_program_writes_into_its_folder(tmp_path: Path) -> None:
    """The options choose the folder and the way to lower the circuit."""
    main(["--output", str(tmp_path / "out"), "--hardware", "bundle"])
    written = tmp_path / "out" / "mlir_bundle"
    assert (written / "mlir_bundle_manifest.json").is_file()


def test_an_unknown_mode_is_refused() -> None:
    """Nothing runs before the mode is known."""
    options: dict[str, Any] = {"hardware_mode": "verilog"}
    with pytest.raises(ValueError, match="^hardware_mode must be 'auto', 'require_verilog', or"):
        run_demonstration(**options)


def test_the_logger_of_the_demonstration_can_still_be_imported() -> None:
    """It has the name of an earlier release, and no message goes to it."""
    with pytest.warns(DeprecationWarning, match="prints its results and logs nothing"):
        assert demonstration_convergence.logger is logging.getLogger("OmniConvergence")
