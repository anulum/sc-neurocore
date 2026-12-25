# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestFloorplanGenerator from former test_decks.py

"""Focused suite: TestFloorplanGenerator from former test_decks.py."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from sc_neurocore.asic_flow.asic_flow import (
    DesignParams,
    FloorplanGenerator,
    PDKConfig,
    PDKType,
)
from tools.host_limits import time_limit


def _refusal(folder: Path, script: str) -> str:
    """Return the only line that a script prints before it ends with an error."""
    path = folder / "script.tcl"
    path.write_text(script, encoding="utf-8")
    ended = subprocess.run(
        ["yosys", "-c", str(path)],
        cwd=folder,
        capture_output=True,
        text=True,
        timeout=time_limit(60),
    )
    assert ended.returncode == 1
    return ended.stderr.strip()


class TestFloorplanGenerator:
    """Floorplan deck generation."""

    def test_generates_tcl(self) -> None:
        """The floorplan deck reads the LEF and initialises the floorplan."""
        pdk = PDKConfig.from_pdk_type(PDKType.SKY130)
        design = DesignParams()
        tcl = FloorplanGenerator.generate(pdk, design)
        assert "initialize_floorplan" in tcl
        assert "read_lef" in tcl

    def test_power_grid(self) -> None:
        """The floorplan deck connects VDD and VSS."""
        pdk = PDKConfig.from_pdk_type(PDKType.SKY130)
        design = DesignParams(power_nets=["VDD", "VSS"])
        tcl = FloorplanGenerator.generate(pdk, design)
        assert "VDD" in tcl
        assert "VSS" in tcl

    def test_single_power_net_omits_two_net_power_grid(self) -> None:
        """A one-net design avoids emitting an invalid power/ground grid pair."""
        pdk = PDKConfig.from_pdk_type(PDKType.SKY130)
        design = DesignParams(power_nets=["VDD"])

        tcl = FloorplanGenerator.generate(pdk, design)

        assert "initialize_floorplan" in tcl
        assert "define_pdn_grid" not in tcl

    @pytest.mark.skipif(shutil.which("yosys") is None, reason="Yosys is required to run Tcl")
    @pytest.mark.parametrize("process", [PDKType.TSMC28, PDKType.INTEL16, PDKType.CUSTOM])
    def test_a_process_without_layout_rules_is_refused(
        self, tmp_path: Path, process: PDKType
    ) -> None:
        """The script names what is missing and ends with an error."""
        script = FloorplanGenerator.generate(PDKConfig.from_pdk_type(process), DesignParams())

        assert _refusal(tmp_path, script) == (
            f"error: the process {process.value} has no layout rules;"
            " state them in PDKConfig.physical_rules"
        )

    @pytest.mark.skipif(shutil.which("yosys") is None, reason="Yosys is required to run Tcl")
    def test_a_second_pair_of_supply_nets_is_refused(self, tmp_path: Path) -> None:
        """No net of the design is left out of the power grid without a word."""
        design = DesignParams(power_nets=["VDD", "VSS", "VDDA", "VSSA"])
        script = FloorplanGenerator.generate(PDKConfig.from_pdk_type(PDKType.SKY130), design)

        assert _refusal(tmp_path, script) == (
            "error: the power grid joins one supply and one ground;"
            " the design names VDD, VSS, VDDA, VSSA"
        )
