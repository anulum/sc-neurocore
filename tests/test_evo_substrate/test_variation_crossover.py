# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestCrossover from former test_variation.py

"""Focused suite: TestCrossover from former test_variation.py."""

from __future__ import annotations

from sc_neurocore.evo_substrate.genome import (
    Genome,
)
from sc_neurocore.evo_substrate.variation import (
    CrossoverEngine,
)


class TestCrossover:
    """Crossing two genomes."""

    def test_crossover_produces_child(self) -> None:
        """Crossover gives a next-generation child with an id."""
        cx = CrossoverEngine(rng_seed=42)
        a = Genome()
        a.compute_id()
        b = Genome()
        b.topology.num_neurons = 64
        b.compute_id()
        child = cx.crossover(a, b)
        assert child.genome_id != ""
        assert child.generation == 1

    def test_crossover_parent_id_format(self) -> None:
        """The child's parent id joins both parents."""
        cx = CrossoverEngine()
        a = Genome()
        a.compute_id()
        b = Genome()
        b.compute_id()
        child = cx.crossover(a, b)
        assert "x" in child.parent_id

    def test_crossover_mixes_genes(self) -> None:
        """The child takes each gene from one parent."""
        cx = CrossoverEngine(rng_seed=7)
        a = Genome()
        a.neuron.tau_fast = 1.0
        a.compute_id()
        b = Genome()
        b.neuron.tau_fast = 100.0
        b.compute_id()
        child = cx.crossover(a, b)
        assert child.neuron.tau_fast in (1.0, 100.0)  # mix

    def test_crossover_hands_down_the_weights_of_the_first_parent(self) -> None:
        """The seed of the weights is no gene of the vector and comes from one parent."""
        child = CrossoverEngine().crossover(Genome(weight_seed=7), Genome(weight_seed=9))
        assert child.weight_seed == 7
