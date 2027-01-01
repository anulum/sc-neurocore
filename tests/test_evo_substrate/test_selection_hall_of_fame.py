# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestHallOfFame from former test_selection.py

"""Focused suite: TestHallOfFame from former test_selection.py."""

from __future__ import annotations

from sc_neurocore.evo_substrate.fitness import (
    FitnessResult,
)
from sc_neurocore.evo_substrate.genome import (
    Genome,
)
from sc_neurocore.evo_substrate.organism import (
    Organism,
)
from sc_neurocore.evo_substrate.selection import (
    HallOfFame,
)


class TestHallOfFame:
    """The hall of fame of best organisms."""

    def test_update(self) -> None:
        """An evaluated organism enters with its fitness."""
        hof = HallOfFame(max_size=3)
        g = Genome()
        g.compute_id()
        org = Organism(genome=g, fitness=FitnessResult(g.genome_id, composite=0.8))
        assert hof.update(org)
        assert hof.best_fitness == 0.8

    def test_max_size(self) -> None:
        """The hall of fame keeps at most its size."""
        hof = HallOfFame(max_size=2)
        for i in range(5):
            g = Genome()
            g.topology.num_neurons = i + 10
            g.compute_id()
            org = Organism(genome=g, fitness=FitnessResult(g.genome_id, composite=i * 0.1))
            hof.update(org)
        assert hof.size == 2

    def test_update_rejects_unevaluated_organism(self) -> None:
        """An unevaluated organism is not admitted."""
        hof = HallOfFame()
        assert hof.update(Organism(genome=Genome())) is False
        assert hof.size == 0

    def test_a_survivor_stands_in_the_hall_once(self) -> None:
        """A genome keeps its best fitness and leaves room for others."""
        hof = HallOfFame(max_size=2)
        genome, other = Genome(), Genome()
        other.topology.num_neurons = 9
        for fitness, entered in ((0.5, True), (0.4, False), (0.5, False), (0.7, True)):
            organism = Organism(genome, fitness=FitnessResult("g", composite=fitness))
            assert hof.update(organism) is entered
        assert hof.update(Organism(other, fitness=FitnessResult("o", composite=0.1)))
        assert [fitness for fitness, _ in hof.entries] == [0.7, 0.1]

    def test_a_candidate_below_a_full_hall_does_not_enter(self) -> None:
        """The answer says whether the candidate was kept."""
        hof = HallOfFame(max_size=1)
        other = Genome()
        other.topology.num_neurons = 9
        assert hof.update(Organism(Genome(), fitness=FitnessResult("g", composite=0.7)))
        assert hof.update(Organism(other, fitness=FitnessResult("o", composite=0.1))) is False
