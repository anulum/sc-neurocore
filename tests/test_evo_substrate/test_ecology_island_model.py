# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestIslandModel from former test_ecology.py

"""Focused suite: TestIslandModel from former test_ecology.py."""

from __future__ import annotations

import numpy as np
from sc_neurocore.evo_substrate.ecology import (
    IslandModel,
)
from sc_neurocore.evo_substrate.fitness import (
    FitnessResult,
)
from sc_neurocore.evo_substrate.genome import (
    Genome,
)
from sc_neurocore.evo_substrate.organism import (
    Organism,
)


class TestIslandModel:
    """Migration between population islands."""

    def test_add_organism(self) -> None:
        """An added organism is counted."""
        im = IslandModel(num_islands=3)
        g = Genome()
        g.compute_id()
        im.add_organism(0, Organism(genome=g))
        assert im.total_population == 1

    def test_migrate(self) -> None:
        """Migration adds at least one migrant."""
        im = IslandModel(num_islands=2, migration_rate=1.0)
        g = Genome()
        g.compute_id()
        im.add_organism(0, Organism(genome=g))
        rng = np.random.default_rng(42)
        im.migrate(rng)
        assert im.total_population >= 2  # original + migrant

    def test_single_island_migration_is_noop(self) -> None:
        """A single island has nowhere to migrate."""
        im = IslandModel(num_islands=1, migration_rate=1.0)
        g = Genome()
        g.compute_id()
        im.add_organism(0, Organism(genome=g))

        assert im.migrate(np.random.default_rng(42)) == 0
        assert im.total_migrations == 0

    def test_zero_rate_skips_every_migration_attempt(self) -> None:
        """A migration rate of 0 moves no one."""
        im = IslandModel(num_islands=2, migration_rate=0.0)
        im.add_organism(0, Organism(genome=Genome()))

        assert im.migrate(np.random.default_rng(42)) == 0
        assert im.total_population == 1

    def test_selected_empty_islands_produce_no_migrants(self) -> None:
        """Empty islands produce no migrants."""
        im = IslandModel(num_islands=2, migration_rate=1.0)

        assert im.migrate(np.random.default_rng(42)) == 0
        assert im.total_population == 0

    def test_the_fittest_organism_migrates(self) -> None:
        """The order of the population plays no part, and a copy is sent."""
        im = IslandModel(num_islands=2, migration_rate=1.0)
        for fitness in (None, 0.2, 0.9, 0.4):
            result = None if fitness is None else FitnessResult("g", composite=fitness)
            im.add_organism(0, Organism(Genome(), fitness=result))
        assert im.islands[0].best_fitness == 0.9
        assert im.islands[1].best_fitness == 0.0
        im.migrate(np.random.default_rng(42))
        migrant = im.islands[1].population[0]
        assert migrant.fitness == FitnessResult("g", composite=0.9)
        assert migrant is not im.islands[0].best
