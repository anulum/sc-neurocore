# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestExtinctionDetector from former test_ecology.py

"""Focused suite: TestExtinctionDetector from former test_ecology.py."""

from __future__ import annotations

import numpy as np
from sc_neurocore.evo_substrate.ecology import (
    ExtinctionDetector,
)
from sc_neurocore.evo_substrate.genome import (
    Genome,
)
from sc_neurocore.evo_substrate.organism import (
    Organism,
)


class TestExtinctionDetector:
    """Detecting and applying extinction events."""

    def test_no_extinction_early(self) -> None:
        """An early check never triggers extinction."""
        ed = ExtinctionDetector(stagnation_gens=5)
        for i in range(3):
            assert ed.check(0.5) is False

    def test_detects_stagnation(self) -> None:
        """Stagnant fitness triggers an extinction."""
        ed = ExtinctionDetector(stagnation_gens=5)
        for _ in range(10):
            ed.check(0.5)  # all same fitness
        assert ed.extinction_count > 0

    def test_apply_kills(self) -> None:
        """An extinction event kills five organisms."""
        ed = ExtinctionDetector(kill_fraction=0.5)
        pop = [Organism(genome=Genome()) for _ in range(10)]
        rng = np.random.default_rng(42)
        killed = ed.apply(pop, rng)
        assert killed == 5

    def test_improving_history_does_not_trigger_extinction(self) -> None:
        """Rising fitness never triggers extinction."""
        ed = ExtinctionDetector(stagnation_gens=3)

        assert ed.check(0.1) is False
        assert ed.check(0.2) is False
        assert ed.check(0.3) is False
        assert ed.extinction_count == 0

    def test_already_retired_members_are_not_counted_again(self) -> None:
        """A complete extinction removes only the two living members."""
        detector = ExtinctionDetector(kill_fraction=1.0)
        population = [Organism(Genome(), alive=alive) for alive in (True, False, True)]
        rng = np.random.default_rng(42)
        assert detector.apply(population, rng) == 2
        assert not any(member.alive for member in population)
        assert detector.apply(population, rng) == 0

    def test_survivors_have_a_whole_window_before_the_next_extinction(self) -> None:
        """Nine generations without progress are three extinctions, not seven."""
        detector = ExtinctionDetector(stagnation_gens=3)
        assert [detector.check(0.5) for _ in range(9)] == [False, False, True] * 3
        assert detector.extinction_count == 3
