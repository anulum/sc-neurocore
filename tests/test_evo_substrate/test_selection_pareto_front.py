# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestParetoFront from former test_selection.py

"""Focused suite: TestParetoFront from former test_selection.py."""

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
    ParetoFront,
)


class TestParetoFront:
    """The Pareto front of organisms."""

    def test_add_non_dominated(self) -> None:
        """A non-dominated organism joins the front."""
        pf = ParetoFront()
        g = Genome()
        g.compute_id()
        org = Organism(
            genome=g,
            fitness=FitnessResult(g.genome_id, accuracy=0.9, energy_score=0.5, latency_score=0.8),
        )
        assert pf.update(org)
        assert pf.size == 1

    def test_dominated_rejected(self) -> None:
        """A dominated organism is rejected."""
        pf = ParetoFront()
        g1 = Genome()
        g1.compute_id()
        org1 = Organism(
            genome=g1,
            fitness=FitnessResult(g1.genome_id, accuracy=0.9, energy_score=0.9, latency_score=0.9),
        )
        pf.update(org1)
        g2 = Genome()
        g2.topology.num_neurons = 8
        g2.compute_id()
        org2 = Organism(
            genome=g2,
            fitness=FitnessResult(g2.genome_id, accuracy=0.5, energy_score=0.5, latency_score=0.5),
        )
        assert not pf.update(org2)

    def test_unevaluated_organism_is_not_added(self) -> None:
        """An unevaluated organism is not added."""
        pf = ParetoFront()
        assert pf.update(Organism(genome=Genome())) is False
        assert pf.size == 0

    def test_a_survivor_stands_in_the_front_once(self) -> None:
        """Evaluating the same organism again does not enter it again."""
        pf = ParetoFront()
        organism = Organism(Genome(), fitness=FitnessResult("g", accuracy=0.5))
        assert pf.update(organism)
        assert pf.update(organism)
        assert pf.front == [organism]

    def test_an_organism_that_became_worse_leaves_the_front(self) -> None:
        """The latest evaluation counts."""
        pf = ParetoFront()
        other = Genome()
        other.topology.num_neurons = 9
        rival = Organism(other, fitness=FitnessResult("o", accuracy=0.4, latency_score=0.9))
        organism = Organism(Genome(), fitness=FitnessResult("g", accuracy=0.5))
        assert pf.update(rival)
        assert pf.update(organism)
        organism.fitness = FitnessResult("g", accuracy=0.3)
        assert pf.update(organism) is False
        assert pf.front == [rival]
