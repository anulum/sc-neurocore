# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the fusion of linear layers

"""Only a layer without a threshold can be multiplied into the next one."""

from __future__ import annotations

import numpy as np

from sc_neurocore.snn_optimizer import layer_fusion
from tests.snn_optimizer_support import run, three_layers


class TestLayerFusion:
    """Multiplying linear layers into the ones that follow them."""

    def test_a_linear_layer_is_fused_and_the_output_stays_the_same(self) -> None:
        """One layer does the work of two, under both names and with the type of the second."""
        g = three_layers()
        g.layers[0].neuron_type = "linear"
        product = g.layers[1].weights @ g.layers[0].weights
        before = run(g)[-1]
        result = layer_fusion(g)
        assert result.layers_fused == 1
        assert [layer.name for layer in g.layers] == ["h1+h2", "out"]
        fused = g.layers[0]
        assert (fused.n_inputs, fused.n_neurons, fused.neuron_type) == (10, 4, "LIF")
        np.testing.assert_array_equal(fused.weights, product)
        np.testing.assert_array_equal(fused.firing_rates, np.full(4, 0.1))
        assert before.any()
        np.testing.assert_array_equal(run(g)[-1], before)

    def test_linear_layers_in_a_row_become_one(self) -> None:
        """The product of the first two layers is fused with the third one."""
        g = three_layers()
        g.layers[0].neuron_type = g.layers[1].neuron_type = "linear"
        before = run(g)[-1]
        assert layer_fusion(g).layers_fused == 2
        assert (len(g.layers), g.layers[0].name) == (1, "h1+h2+out")
        np.testing.assert_array_equal(run(g)[-1], before)

    def test_a_silent_layer_is_not_fused(self) -> None:
        """Nothing passes a silent layer, and the product of the weights would let it through."""
        g = three_layers()
        g.layers[1].weights[:] = -np.abs(g.layers[1].weights)
        before = run(g)
        assert before[0].any()
        assert not before[1].any()
        g.layers[1].firing_rates = before[1].mean(axis=0)
        assert layer_fusion(g).layers_fused == 0
        assert len(g.layers) == 3

    def test_no_fusion_active_layers(self) -> None:
        """Layers of spiking neurons are not fused."""
        assert layer_fusion(three_layers()).layers_fused == 0

    def test_a_linear_last_layer_stays(self) -> None:
        """There is no layer after the last one to multiply it into."""
        g = three_layers()
        g.layers[-1].neuron_type = "linear"
        assert layer_fusion(g).layers_fused == 0
