# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestPlaceRouteGenerator from former test_decks.py

"""Focused suite: TestPlaceRouteGenerator from former test_decks.py."""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest

from sc_neurocore.asic_flow.asic_flow import (
    DesignParams,
    PDKConfig,
    PDKType,
    PlaceRouteGenerator,
)
from tools.host_limits import time_limit


class TestPlaceRouteGenerator:
    """Place-and-route deck generation."""

    def test_generates_tcl(self) -> None:
        """The deck places, builds the clock tree and routes."""
        pdk = PDKConfig.from_pdk_type(PDKType.SKY130)
        design = DesignParams()
        tcl = PlaceRouteGenerator.generate(pdk, design)
        assert "global_placement" in tcl
        assert "detailed_route" in tcl
        assert "clock_tree_synthesis" in tcl

    def test_utilisation(self) -> None:
        """The deck carries the design's utilisation of 0.60."""
        pdk = PDKConfig.from_pdk_type(PDKType.SKY130)
        design = DesignParams(utilisation=0.6)
        tcl = PlaceRouteGenerator.generate(pdk, design)
        assert "0.60" in tcl

    def test_cell_prefix(self) -> None:
        """The deck uses the PDK's cell prefix."""
        pdk = PDKConfig.from_pdk_type(PDKType.SKY130)
        design = DesignParams()
        tcl = PlaceRouteGenerator.generate(pdk, design)
        assert pdk.cell_prefix in tcl

    def test_a_process_that_states_less_gets_no_empty_command(self) -> None:
        """Without excluded cells or wire values the deck leaves their commands out."""
        pdk = PDKConfig.from_pdk_type(PDKType.SKY130)
        rules = pdk.physical_rules
        assert rules is not None
        less = replace(pdk, excluded_cells=(), physical_rules=replace(rules, wires=()))
        stated = PlaceRouteGenerator.generate(pdk, DesignParams()).splitlines()
        bare = PlaceRouteGenerator.generate(less, DesignParams()).splitlines()

        left_out = [line for line in stated if line not in bare]
        assert [line.split()[0] for line in left_out] == [
            "set_dont_use",
            "set_cmd_units",
            *["set_layer_rc"] * len(rules.wires),
        ]
        assert bare == [line for line in stated if line not in left_out]

    def test_only_a_process_with_a_comparison_gets_the_circuit_of_the_layout(self) -> None:
        """The deck writes the netlist for the mask comparison where one is described."""
        pdk = PDKConfig.from_pdk_type(PDKType.SKY130)
        rules = pdk.physical_rules
        assert rules is not None and rules.comparison_deck is not None
        plain = replace(pdk, physical_rules=replace(rules, comparison_deck=None))
        design = DesignParams(top_module="bank")
        stated = PlaceRouteGenerator.generate(pdk, design).splitlines()
        bare = PlaceRouteGenerator.generate(plain, design).splitlines()

        cells = rules.comparison_deck.cell_circuits
        written = f'write_cdl -include_fillers -masters "{cells}" bank_final.cdl'
        assert [line for line in stated if line not in bare] == [written]
        assert bare == [line for line in stated if line != written]

    @pytest.mark.skipif(shutil.which("yosys") is None, reason="Yosys is required to run Tcl")
    @pytest.mark.parametrize("process", [PDKType.TSMC28, PDKType.INTEL16, PDKType.CUSTOM])
    def test_a_process_without_layout_rules_is_refused(
        self, tmp_path: Path, process: PDKType
    ) -> None:
        """The script names what is missing and ends with an error."""
        script = tmp_path / "script.tcl"
        script.write_text(
            PlaceRouteGenerator.generate(PDKConfig.from_pdk_type(process), DesignParams()),
            encoding="utf-8",
        )
        ended = subprocess.run(
            ["yosys", "-c", str(script)],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            timeout=time_limit(60),
        )
        assert ended.returncode == 1
        assert f"the process {process.value} has no layout rules" in ended.stderr
