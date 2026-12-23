# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the merging of neurons with the same weights

"""Neurons that repeat another one go, and the next layer receives the same input as before."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from sc_neurocore.snn_optimizer import LayerNode, SNNGraph, redundancy_elimination
from tests.snn_optimizer_support import run, three_layers


def two_layers(hidden: np.ndarray, out: np.ndarray) -> SNNGraph:
    """Build a network from the weights of its hidden layer and of its output layer."""
    return SNNGraph(
        layers=[
            LayerNode("h", hidden.shape[1], len(hidden), hidden.copy()),
            LayerNode("out", len(hidden), len(out), out.copy()),
        ]
    )


class TestRedundancyElimination:
    """Merging neurons with nearly the same weights."""

    def test_merges_identical(self) -> None:
        """Two equal neurons and a nearly equal one become one with the mean of their weights."""
        rng = np.random.default_rng(1)
        first = rng.standard_normal(4)
        hidden = np.stack([first, first, first + 0.001 * rng.standard_normal(4)])
        g = two_layers(hidden, np.array([[1.0, 0.9, 0.5]]))
        g.layers[0].firing_rates = np.array([0.1, 0.2, 0.3])
        result = redundancy_elimination(g, correlation_threshold=0.99)
        assert result.neurons_removed == 2
        np.testing.assert_allclose(g.layers[0].weights, [hidden.mean(axis=0)])
        np.testing.assert_allclose(g.layers[1].weights, [[2.4]])
        np.testing.assert_array_equal(g.layers[0].firing_rates, [0.1])
        assert (g.layers[0].n_neurons, g.layers[1].n_inputs) == (1, 1)
        assert (result.params_before, result.params_after) == (15, 5)

    def test_merging_equal_neurons_keeps_the_output(self) -> None:
        """The spikes of the output are the same when repeated neurons are merged."""
        g = three_layers()
        g.layers[0].weights[[3, 6]] = g.layers[0].weights[0]
        g.layers[1].weights[2] = g.layers[1].weights[1]
        before = run(g)[-1]
        assert redundancy_elimination(g).neurons_removed == 3
        assert [layer.n_neurons for layer in g.layers] == [6, 3, 2]
        assert before.any()
        np.testing.assert_array_equal(run(g)[-1], before)

    @pytest.mark.parametrize("count", [6, 7, 11, 13])
    def test_the_mean_of_equal_weights_is_not_rounded(self, count: int) -> None:
        """However many equal neurons are merged, the one that stays has their very weights."""
        first = np.random.default_rng(1).standard_normal((1, 500))
        g = two_layers(np.repeat(first, count, axis=0), np.ones((1, count)))
        assert redundancy_elimination(g).neurons_removed == count - 1
        np.testing.assert_array_equal(g.layers[0].weights, first)
        np.testing.assert_array_equal(g.layers[1].weights, [[count]])

    def test_no_redundancy(self) -> None:
        """Distinct neurons are kept."""
        assert redundancy_elimination(three_layers()).neurons_removed == 0

    @pytest.mark.parametrize("factor", [0.5, 2.0, -1.0])
    def test_the_same_direction_is_not_the_same_neuron(self, factor: float) -> None:
        """A neuron with twice the weights fires more often, and one with opposite weights never."""
        g = two_layers(np.array([[0.3, 0.4], [0.3 * factor, 0.4 * factor]]), np.array([[1.0, 1.0]]))
        assert redundancy_elimination(g).neurons_removed == 0

    def test_a_neuron_merged_once_is_not_merged_again(self) -> None:
        """A neuron already merged into an earlier keeper is skipped by a later, similar one.

        Neuron 2 (at 7 degrees) is above 0.99 with neuron 0 (0 degrees) and with neuron 1 (14
        degrees), while neurons 0 and 1 are not that close; it is merged once, into neuron 0.
        """
        angles = np.radians([0.0, 14.0, 7.0])
        weights = np.stack([np.cos(angles), np.sin(angles)], axis=1)
        g = two_layers(weights, np.array([[1.0, 10.0, 100.0]]))
        result = redundancy_elimination(g, correlation_threshold=0.99)
        assert result.neurons_removed == 1
        np.testing.assert_allclose(g.layers[0].weights[0], (weights[0] + weights[2]) / 2.0)
        np.testing.assert_allclose(g.layers[0].weights[1], weights[1])
        np.testing.assert_allclose(g.layers[1].weights, [[101.0, 10.0]])

    def test_zero_weight_neurons_are_skipped_without_dividing(self) -> None:
        """Neurons whose weights are all zero have no direction: they are not merged."""
        g = two_layers(np.array([[0.0, 0.0], [0.0, 0.0], [1.0, 0.0]]), np.ones((1, 3)))
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = redundancy_elimination(g)
        assert result.neurons_removed == 0
        assert g.layers[0].n_neurons == 3

    def test_whole_numbers_are_averaged_without_rounding(self) -> None:
        """The mean of nearly equal integer weights is not cut to an integer."""
        g = two_layers(np.array([[100, 100], [101, 100]]), np.array([[1, 2]]))
        assert redundancy_elimination(g, correlation_threshold=0.98).neurons_removed == 1
        np.testing.assert_allclose(g.layers[0].weights, [[100.5, 100.0]])
        np.testing.assert_array_equal(g.layers[1].weights, [[3]])

    @pytest.mark.parametrize("name", ["int8", "uint8", "int16", "float16"])
    def test_a_sum_beyond_the_type_of_the_weights_is_kept(self, name: str) -> None:
        """Two outgoing weights at the end of a small type add up, and the output stays the same."""
        most = np.iinfo(name).max if "int" in name else np.finfo(name).max
        g = two_layers(np.ones((2, 3), dtype=name), np.array([[most, most], [1, 0]], dtype=name))
        before = run(g)[-1]
        assert redundancy_elimination(g).neurons_removed == 1
        np.testing.assert_array_equal(g.layers[1].weights, [[2.0 * float(most)], [1.0]])
        assert before[:, 0].any()
        np.testing.assert_array_equal(run(g)[-1], before)

    @pytest.mark.parametrize("name", ["int8", "float16", "float32", "float64", "longdouble"])
    def test_merged_weights_are_stored_in_double_precision_or_wider(self, name: str) -> None:
        """Both layers of a merge keep every digit of their weights, whatever type these had."""
        stored = np.dtype("longdouble" if name == "longdouble" else "float64")
        part = 3 if name == "int8" else np.ones((), dtype=name) / 3
        g = two_layers(np.full((2, 2), part, dtype=name), np.full((1, 2), part, dtype=name))
        assert redundancy_elimination(g).neurons_removed == 1
        assert [layer.weights.dtype for layer in g.layers] == [stored, stored]
        np.testing.assert_array_equal(g.layers[0].weights, np.full((1, 2), part, dtype=stored))
        np.testing.assert_array_equal(g.layers[1].weights, [[2 * np.asarray(part, dtype=stored)]])

    def test_neurons_look_alike_only_by_their_true_products(self) -> None:
        """In eight bits their product and the larger square both wrap to 32, as for equal ones."""
        g = two_layers(np.array([[12, 12], [20, 4]], dtype=np.int8), np.ones((1, 2)))
        assert redundancy_elimination(g).neurons_removed == 0

    def test_equal_outputs_stay(self) -> None:
        """The outputs of a network keep their number and their order."""
        g = two_layers(np.eye(2), np.array([[1.0, 2.0], [1.0, 2.0]]))
        assert redundancy_elimination(g).neurons_removed == 0
        assert g.layers[-1].n_neurons == 2
