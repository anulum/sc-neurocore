# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the removal of neurons that never fire

"""Neurons without spikes go, and the network puts out the same as before."""

from __future__ import annotations

import numpy as np

from sc_neurocore.snn_optimizer import LayerNode, SNNGraph, dead_neuron_elimination
from tests.snn_optimizer_support import run, three_layers


class TestDeadNeuronElimination:
    """Removing neurons that never fire."""

    def test_removes_dead(self) -> None:
        """Silent neurons go with their rows and with their columns in the next layer."""
        rng = np.random.default_rng(1)
        rates = np.array([0.1, 0.0, 0.15, 0.0, 0.2, 0.0])
        hidden, out = rng.standard_normal((6, 4)), rng.standard_normal((2, 6))
        g = SNNGraph(
            layers=[
                LayerNode("h", 4, 6, hidden, firing_rates=rates),
                LayerNode("out", 6, 2, out, firing_rates=np.full(2, 0.1)),
            ]
        )
        result = dead_neuron_elimination(g)
        assert result.neurons_removed == 3
        assert (g.layers[0].n_neurons, g.layers[1].n_inputs) == (3, 3)
        np.testing.assert_array_equal(g.layers[0].weights, hidden[::2])
        np.testing.assert_array_equal(g.layers[1].weights, out[:, ::2])
        np.testing.assert_array_equal(g.layers[0].firing_rates, rates[::2])
        assert (result.params_before, result.params_after) == (36, 18)

    def test_the_network_without_its_dead_neurons_puts_out_the_same(self) -> None:
        """With the measured rates of a run, that run gives the same output spikes afterwards."""
        g = three_layers()
        g.layers[0].weights[[1, 5]] = -1.0
        spikes = run(g)
        for layer, fired in zip(g.layers, spikes):
            layer.firing_rates = fired.mean(axis=0)
        assert dead_neuron_elimination(g, threshold=0.0).neurons_removed >= 2
        assert spikes[-1].any()
        np.testing.assert_array_equal(run(g)[-1], spikes[-1])

    def test_no_dead(self) -> None:
        """A graph without silent neurons is unchanged."""
        assert dead_neuron_elimination(three_layers()).neurons_removed == 0

    def test_no_firing_rates(self) -> None:
        """A layer without firing rates is unchanged."""
        g = three_layers()
        for layer in g.layers:
            layer.firing_rates = None
        assert dead_neuron_elimination(g).neurons_removed == 0
        assert g.total_neurons == 14

    def test_a_linear_layer_has_no_dead_neurons(self) -> None:
        """A neuron without a threshold hands on its sum, whatever firing rate the layer names."""
        g = three_layers()
        g.layers[0].neuron_type = "linear"
        g.layers[0].firing_rates = np.zeros(8)
        before = run(g)[-1]
        assert dead_neuron_elimination(g).neurons_removed == 0
        assert before.any()
        np.testing.assert_array_equal(run(g)[-1], before)

    def test_a_neuron_with_an_unknown_rate_stays(self) -> None:
        """A rate that is not a number does not say that the neuron never fires."""
        g = three_layers()
        g.layers[0].firing_rates = np.array([0.1, np.nan, 0.0, 0.1, 0.1, 0.1, 0.1, 0.1])
        kept = np.delete(g.layers[0].weights, 2, axis=0)
        assert dead_neuron_elimination(g).neurons_removed == 1
        np.testing.assert_array_equal(g.layers[0].weights, kept)

    def test_a_silent_output_stays(self) -> None:
        """The outputs of a network keep their number and their order."""
        g = three_layers()
        g.layers[-1].firing_rates = np.array([0.0, 0.2])
        assert dead_neuron_elimination(g).neurons_removed == 0
        assert g.layers[-1].n_neurons == 2
