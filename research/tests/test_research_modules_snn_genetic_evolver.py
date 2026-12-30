# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Genetic selection on packed inference layers

"""Follow selection, crossover and mutation through the outputs of real layers."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pytest

from sc_neurocore.layers.vectorized_layer import VectorizedSCLayer
from sc_neurocore.learning.neuroevolution import SNNGeneticEvolver


@pytest.fixture(autouse=True)
def repeatable_selection() -> Iterator[None]:
    """Keep the evolver's NumPy draws reproducible and local to each experiment."""
    state = np.random.get_state()
    try:
        np.random.seed(19)
        yield
    finally:
        np.random.set_state(state)


def _layer() -> VectorizedSCLayer:
    """Build a three-channel layer with independently drawn synapses."""
    return VectorizedSCLayer(n_inputs=3, n_neurons=3, length=4096, use_gpu=False)


def _response(layer: VectorizedSCLayer) -> float:
    """Score the response of the second neuron to the first two channels."""
    return float(layer.forward([1.0, 1.0, 0.0])[1])


class TestSNNGeneticEvolver:
    """Exercise the population through complete generations."""

    def test_construction(self) -> None:
        """The default population has twenty independent, working layers."""
        evolver = SNNGeneticEvolver(_layer, _response)
        assert len(evolver.population) == len({id(layer) for layer in evolver.population}) == 20
        responses = [_response(layer) for layer in evolver.population]
        assert 0.0 <= min(responses) < max(responses) <= 2.0
        for layer in evolver.population:
            np.testing.assert_array_equal(layer.forward(np.zeros(3)), np.zeros(3))

    def test_evolve_returns_best(self) -> None:
        """The winner led the last evaluated generation and retains its response."""
        evaluations: list[tuple[VectorizedSCLayer, float]] = []

        def fitness(layer: VectorizedSCLayer) -> float:
            """Retain the observed response at the time of evaluation."""
            score = _response(layer)
            evaluations.append((layer, score))
            return score

        evolver = SNNGeneticEvolver(_layer, fitness)
        best = evolver.evolve(generations=3)
        size = len(evolver.population)
        assert len(evaluations) == 3 * size
        last = evaluations[-size:]
        assert any(layer is best for layer, _ in last)
        assert _response(best) == max(score for _, score in last)
        assert _response(best) >= max(score for _, score in evaluations[:size])

    def test_crossover(self) -> None:
        """With mutation off each child inherits its nine weights from at most two layers."""
        evolver = SNNGeneticEvolver(_layer, _response)
        evolver.mutation_rate = 0.0
        parents = tuple(evolver.population)
        sources = np.stack([parent.weights for parent in parents])
        evolver.evolve(generations=1)
        mixed = False
        for child in evolver.population:
            assert child.weights.shape == (3, 3)
            matches = sources == child.weights
            assert matches.any(axis=0).all()
            contributors = np.count_nonzero(matches.any(axis=(1, 2)))
            assert contributors <= 2
            if contributors == 2:
                mixed = True
        assert mixed

    def test_mutate(self) -> None:
        """With identical parents only mutation can change a descendant's response."""
        initial = np.tile([0.0, 0.5, 1.0], (3, 1))

        def exported_layer() -> VectorizedSCLayer:
            """Start every generation with the same exported weight matrix."""
            return VectorizedSCLayer.from_exported_weights(
                {"weight": initial}, length=8192, use_gpu=False, seed=31
            )

        evolver = SNNGeneticEvolver(exported_layer, _response)
        evolver.mutation_rate = 1.0
        parents = tuple(evolver.population)
        original = _response(parents[0])
        evolver.evolve(generations=1)
        children = [one for one in evolver.population if all(one is not p for p in parents)]
        assert len(children) == 16
        for child in children:
            assert np.all((child.weights >= 0.0) & (child.weights <= 1.0))
            assert np.all(child.weights[:, 1] != 0.5)
            assert _response(child) == pytest.approx(child.weights[1, :2].sum(), abs=0.05)
        assert any(abs(_response(child) - original) > 0.1 for child in children)
        for parent in parents:
            np.testing.assert_array_equal(parent.weights, initial)
