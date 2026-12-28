# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Vivado test of the ADC-to-spike quantiser, skipped without Vivado

"""Vivado-gated synthesis contract for the ADC-to-spike quantiser."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
HDL = REPO_ROOT / "hdl" / "sensors" / "adc_to_spike_quantiser.v"


def test_adc_to_spike_quantiser_vivado_ci_elaborates(tmp_path: Path) -> None:
    """Vivado elaborates the quantiser, on a runner that has it and asks for this check."""
    if os.environ.get("MIF_VIVADO_CI") != "1":
        pytest.skip("NEU-C.5 Vivado-CI gated: set MIF_VIVADO_CI=1 on a Vivado 2024.2 runner")
    vivado = shutil.which("vivado")
    if vivado is None:
        pytest.skip("NEU-C.5 Vivado-CI gated: Vivado executable is not installed on this host")

    tcl = tmp_path / "elaborate_adc_to_spike.tcl"
    tcl.write_text(
        "\n".join(
            [
                f"read_verilog -sv {HDL}",
                "synth_design -rtl -top adc_to_spike_quantiser -part xczu3eg-sbva484-1-e",
                "quit",
                "",
            ]
        ),
        encoding="utf-8",
    )
    subprocess.run([vivado, "-mode", "batch", "-source", str(tcl)], cwd=tmp_path, check=True)
