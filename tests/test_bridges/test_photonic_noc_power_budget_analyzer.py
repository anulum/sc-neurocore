# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestPowerBudgetAnalyzer from former test_photonic_noc.py

"""Focused suite: TestPowerBudgetAnalyzer from former test_photonic_noc.py."""

from __future__ import annotations

import numpy as np
import pytest

from sc_neurocore.bridges.photonic_noc import (
    PhotonicCircuitDesign,
    PowerBudgetAnalyzer,
    SCToPhotonic,
)


class TestPowerBudgetAnalyzer:
    """Power budget analysis tests."""

    def test_analyze(self, simple_design: PhotonicCircuitDesign) -> None:
        """The power budget covers paths and a worst margin."""
        pba = PowerBudgetAnalyzer()
        result = pba.analyze(simple_design)
        assert result["n_paths"] > 0
        assert "worst_margin_db" in result

    def test_all_paths_have_margin(self, simple_design: PhotonicCircuitDesign) -> None:
        """Each path reports its margin and a verdict."""
        result = PowerBudgetAnalyzer().analyze(simple_design)
        for path in result["paths"]:
            assert "margin_db" in path
            assert "passed" in path

    @pytest.mark.parametrize(("targets", "stages"), [(1, 0), (2, 1), (3, 2), (4, 2), (5, 3)])
    def test_a_source_divides_its_light(self, targets: int, stages: int) -> None:
        """Every stage of splitters halves the power and loses 0.3 dB itself."""
        adjacency = np.zeros((targets + 1, targets + 1))
        adjacency[0, 1:] = 1.0
        design = SCToPhotonic().compile(adjacency)
        result = PowerBudgetAnalyzer().analyze(design)
        assert result["n_paths"] == targets
        for path, waveguide in zip(result["paths"], design.waveguides, strict=True):
            assert path["splitter_loss_db"] == pytest.approx(stages * (3.0103 + 0.3), abs=1e-4)
            assert path["mzi_loss_db"] == 0.5
            assert path["margin_db"] == pytest.approx(
                20.0 - stages * 3.3103 - waveguide.loss_db - 0.5, abs=1e-4
            )

    def test_both_directions_are_signals_with_the_gate_of_their_target(self) -> None:
        """Node 2 listens to 0 and 1, and node 0 to node 2."""
        adjacency = np.zeros((3, 3))
        adjacency[0, 2] = adjacency[1, 2] = adjacency[2, 0] = 1.0
        design = SCToPhotonic().compile(adjacency)
        design.mzi_gates[0].insertion_loss_db = 2.0  # The gate at node 0.
        result = PowerBudgetAnalyzer().analyze(design)
        losses = {(path["source"], path["target"]): path["mzi_loss_db"] for path in result["paths"]}
        assert losses == {(0, 2): 0.5, (2, 0): 2.0, (1, 2): 0.5}

    def test_one_source_cannot_feed_everybody(self) -> None:
        """Sixty-four targets need six stages, which leave less than the detector needs."""
        adjacency = np.zeros((65, 65))
        adjacency[0, 1:] = 1.0
        design = SCToPhotonic().compile(adjacency)
        result = PowerBudgetAnalyzer().analyze(design)
        assert result["n_failed"] == sum(not path["passed"] for path in result["paths"]) > 0
        assert result["worst_margin_db"] == min(path["margin_db"] for path in result["paths"]) < 0
