# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Predators and prey of the co-evolution arena

"""The arena counts its organisms, pairs them and keeps their roles apart."""

from __future__ import annotations

import pickle

from sc_neurocore.evo_substrate.ecology import (
    CoevolutionArena,
    CoevoRole,
)
from sc_neurocore.evo_substrate.genome import (
    Genome,
)
from sc_neurocore.evo_substrate.organism import (
    Organism,
)


class TestCoevolution:
    """Organisms interacting in a coevolution arena."""

    def test_arena(self) -> None:
        """Two added organisms are counted in the arena."""
        arena = CoevolutionArena()
        g1 = Genome()
        g1.topology.num_neurons = 32
        g1.compute_id()
        g2 = Genome()
        g2.topology.num_neurons = 8
        g2.compute_id()
        arena.add_predator(Organism(genome=g1))
        arena.add_prey(Organism(genome=g2))
        assert arena.total_organisms == 2

    def test_interactions(self) -> None:
        """Two organisms give two interaction results."""
        arena = CoevolutionArena()
        g1 = Genome()
        g1.topology.num_neurons = 32
        g1.compute_id()
        g2 = Genome()
        g2.topology.num_neurons = 8
        g2.compute_id()
        arena.add_predator(Organism(genome=g1))
        arena.add_prey(Organism(genome=g2))
        results = arena.evaluate_interactions()
        assert len(results) == 2

    def test_the_roles_are_distinct(self) -> None:
        """A predator is not equal to a prey, and a role can key a mapping."""
        arena = CoevolutionArena()
        arena.add_predator(Organism(genome=Genome()))
        arena.add_prey(Organism(genome=Genome()))
        assert arena.predators[0].role is CoevoRole.PREDATOR
        assert arena.predators[0].role != arena.prey[0].role
        assert len(set(CoevoRole)) == 3

    def test_a_role_is_found_by_its_value(self) -> None:
        """Each value names its role, and a stored role comes back as the same one."""
        for value in ("predator", "prey", "symbiont"):
            role = CoevoRole(value)
            assert role.value == value
            assert pickle.loads(pickle.dumps(role)) is role
