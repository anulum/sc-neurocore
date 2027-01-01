# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestHWFitness from former test_fitness.py

"""Focused suite: TestHWFitness from former test_fitness.py."""

from __future__ import annotations

import pytest

from sc_neurocore.evo_substrate.fitness import (
    HWFitnessCollector,
    HWFitnessReport,
)


class TestHWFitness:
    """Hardware fitness reports."""

    def test_report(self) -> None:
        """A hardware report has a positive composite."""
        r = HWFitnessReport("test_id", fpga_accuracy=0.9, fmax_mhz=200.0)
        assert r.hw_composite > 0

    def test_collector(self) -> None:
        """The collector finds a stored report and not a missing one."""
        col = HWFitnessCollector()
        col.submit(HWFitnessReport("g1", fpga_accuracy=0.8))
        assert col.total_reports == 1
        assert col.get("g1") is not None
        assert col.get("nonexistent") is None

    def test_a_clock_that_was_not_measured_scores_nothing(self) -> None:
        """A faster clock is better, and no figure is not the best one."""
        unknown, slow, fast = (
            HWFitnessReport("g", fpga_accuracy=0.8, fmax_mhz=clock).hw_composite
            for clock in (0.0, 100.0, 400.0)
        )
        assert unknown == slow == pytest.approx(0.6)
        assert fast == pytest.approx(0.6 + 0.3 * 0.75)
