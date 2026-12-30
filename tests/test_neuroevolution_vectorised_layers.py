# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Neuroevolution of vectorised layers

"""The evolved weights are the weights that the layer computes with."""

from __future__ import annotations

from itertools import count

import numpy as np
import numpy.typing as npt
import pytest

from sc_neurocore.layers.fusion import SCFusionLayer
from sc_neurocore.layers.sc_learning_layer import SCLearningLayer
from sc_neurocore.layers.vectorized_layer import VectorizedSCLayer
from sc_neurocore.learning.neuroevolution import SNNGeneticEvolver


def _layer() -> VectorizedSCLayer:
    """Build a random layer with long streams, so that its output has little noise."""
    return VectorizedSCLayer(n_inputs=5, n_neurons=2, length=8192)


def _output(layer: VectorizedSCLayer) -> npt.NDArray[np.float64]:
    """Give the sums of the weights as the layer computes them."""
    return np.asarray(layer.forward(np.ones(5)))


def test_every_descendant_computes_with_its_own_weights() -> None:
    """The sums from the streams are those of the stored weights in the whole population."""
    np.random.seed(1)
    evolver = SNNGeneticEvolver(_layer, lambda layer: float(_output(layer)[0]))
    evolver.evolve(generations=4)
    for layer in evolver.population:
        np.testing.assert_allclose(_output(layer), layer.weights.sum(axis=1), atol=0.08)


def test_without_mutation_a_child_takes_every_weight_from_its_parents() -> None:
    """Each weight of the second generation stood at the same place in the first one."""
    np.random.seed(7)
    evolver = SNNGeneticEvolver(_layer, lambda layer: float(layer.weights.sum()))
    evolver.mutation_rate = 0.0
    first = [layer.weights.copy() for layer in evolver.population]
    evolver.evolve(generations=1)
    assert len(evolver.population) == len(first) == 20
    mixed = 0
    for layer in evolver.population:
        assert np.any([layer.weights == weights for weights in first], axis=0).all()
        mixed += not any(np.array_equal(layer.weights, weights) for weights in first)
    assert mixed > 10


def test_layers_without_weights_are_selected_and_drawn_anew() -> None:
    """A fusion layer has nothing to cross or to mutate: the elite stays, the rest is new."""

    def layer() -> SCFusionLayer:
        return SCFusionLayer({"audio": 2, "video": 2}, {"audio": np.random.rand(), "video": 1.0})

    def audio(one: SCFusionLayer) -> float:
        return float(one.fusion_weights["audio"])

    np.random.seed(8)
    evolver = SNNGeneticEvolver(layer, audio)
    first = sorted(evolver.population, key=audio, reverse=True)
    best = evolver.evolve(generations=1)
    assert best is first[0]
    assert evolver.population[:4] == first[:4]
    assert not {id(one) for one in evolver.population[4:]} & {id(one) for one in first}


def test_the_population_moves_towards_the_target() -> None:
    """Two outputs reach a target that no layer of the first population is near to."""
    target = np.array([0.5, 4.5])

    def fitness(layer: VectorizedSCLayer) -> float:
        return -float(np.abs(_output(layer) - target).max())

    np.random.seed(2)
    evolver = SNNGeneticEvolver(_layer, fitness)
    start = max(fitness(layer) for layer in evolver.population)
    best = evolver.evolve(generations=40)
    assert start < -0.5
    assert fitness(best) > -0.2
    assert evolver.population[0] is best


def test_bipolar_weights_keep_their_sign() -> None:
    """Descendants of bipolar layers have negative weights, up to the lowest one."""
    np.random.seed(3)
    evolver = SNNGeneticEvolver(
        lambda: VectorizedSCLayer(n_inputs=5, n_neurons=2, length=8192, sc_mode="bipolar"),
        lambda layer: -float(layer.weights.sum()),
    )
    best = evolver.evolve(generations=60)
    assert best.weights.sum() < -9.0
    assert all(layer.weights.min() >= -1.0 for layer in evolver.population)
    np.testing.assert_allclose(_output(best), best.weights.sum(axis=1), atol=0.15)


def test_sparse_layers_evolve_with_their_connections() -> None:
    """A child has every connection from one of its parents and computes with its weights."""

    def layer() -> VectorizedSCLayer:
        return VectorizedSCLayer(
            n_inputs=30, n_neurons=4, length=4096, sparse=True, connectivity=0.2
        )

    np.random.seed(4)
    evolver = SNNGeneticEvolver(layer, lambda one: float(one.weights_csr.sum()))
    first = max(one.weights_csr.sum() for one in evolver.population)
    known = np.any([one.mask_csr.toarray() > 0 for one in evolver.population], axis=0)
    best = evolver.evolve(generations=30)
    assert best.weights_csr.sum() > first + 3.0
    for one in evolver.population:
        assert known[one.mask_csr.toarray() > 0].all()
        assert one.mask_csr.nnz == one.weights_csr.nnz < 60
        sums = one.weights_csr.toarray().sum(axis=1)
        np.testing.assert_allclose(one.forward(np.ones(30)), sums, atol=0.15)


def test_a_learning_layer_keeps_its_range() -> None:
    """The weights of the synapses evolve, inside the range that the layer sets."""
    seeds = count(1)

    def layer() -> SCLearningLayer:
        """Give each layer its own reproducible weights and bitstreams."""
        return SCLearningLayer(
            n_inputs=4, n_neurons=2, w_min=0.2, w_max=0.7, length=16, base_seed=next(seeds)
        )

    np.random.seed(5)
    evolver = SNNGeneticEvolver(layer, lambda one: float(one.get_weights().sum()))
    best = evolver.evolve(generations=30)
    assert best.get_weights().sum() > 5.0
    for one in evolver.population:
        assert 0.2 <= one.get_weights().min() <= one.get_weights().max() <= 0.7


def test_the_best_of_a_small_population_survives() -> None:
    """When a fifth of the population is below one, exactly one top scorer survives."""
    np.random.seed(6)

    def fitness(layer: VectorizedSCLayer) -> float:
        """Rank a layer by the sum of all its weights."""
        return float(layer.weights.sum())

    evolver = SNNGeneticEvolver(_layer, fitness)
    evolver.population_size = 3
    evolver.evolve(generations=1)
    for _ in range(5):
        previous = tuple(evolver.population)
        assert len(previous) == 3
        top_score = max(map(fitness, previous))
        winners = [(one, one.weights.copy()) for one in previous if fitness(one) == top_score]
        best = evolver.evolve(generations=1)
        assert len(evolver.population) == 3
        assert best is evolver.population[0]
        assert any(
            best is one and np.array_equal(best.weights, weights) for one, weights in winners
        )
        assert all(child is not old for child in evolver.population[1:] for old in previous)


def test_no_generation_is_refused() -> None:
    """Without an evaluation there is no best layer."""
    with pytest.raises(ValueError, match="generations must be >= 1, got 0"):
        SNNGeneticEvolver(_layer, lambda layer: 0.0).evolve(generations=0)
