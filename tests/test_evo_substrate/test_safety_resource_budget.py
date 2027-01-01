# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestResourceBudget from former test_safety.py

"""Focused suite: TestResourceBudget from former test_safety.py."""

from __future__ import annotations

from sc_neurocore.evo_substrate.genome import (
    Genome,
)
from sc_neurocore.evo_substrate.safety import (
    ResourceBudget,
)


class TestResourceBudget:
    """The hardware resource budget."""

    def test_within_budget(self) -> None:
        """A small genome is within budget."""
        rb = ResourceBudget(max_neurons=1024)
        g = Genome()
        ok, violations = rb.check(g)
        assert ok
        assert violations == []

    def test_exceeds_budget(self) -> None:
        """A large genome exceeds the budget."""
        rb = ResourceBudget(max_neurons=8)
        g = Genome()  # default 16 neurons
        ok, violations = rb.check(g)
        assert not ok
        assert len(violations) > 0

    def test_exceeds_area_budget(self) -> None:
        """An oversized area is reported as an area violation."""
        rb = ResourceBudget(max_neurons=1024, max_area_um2=100.0)
        g = Genome()
        g.topology.num_neurons = 32
        g.topology.bitstream_length = 64

        ok, violations = rb.check(g)

        assert not ok
        assert any(violation.startswith("area=") for violation in violations)

    def test_exceeds_power_budget(self) -> None:
        """A known power is held against the budget, also one that is no number."""
        budget = ResourceBudget(max_power_mw=5.0)
        assert budget.check(Genome(), power_mw=5.0) == (True, [])
        assert budget.check(Genome(), power_mw=5.5) == (False, ["power=5.5>5.0"])
        assert budget.check(Genome(), power_mw=float("nan"))[0] is False
