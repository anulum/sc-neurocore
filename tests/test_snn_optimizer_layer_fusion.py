# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the fusion of linear layers

"""Only a layer without a threshold can be multiplied into the next one."""

from __future__ import annotations

import numpy as np
import pytest

from sc_neurocore.snn_optimizer import LayerNode, SNNGraph, layer_fusion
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

    @pytest.mark.parametrize("name", ["int8", "uint8", "int16", "float16"])
    def test_a_product_beyond_the_type_of_the_weights_is_kept(self, name: str) -> None:
        """The product of two weights near the end of a small type is not cut to that type."""
        most = np.iinfo(name).max if "int" in name else np.finfo(name).max
        g = SNNGraph(
            layers=[
                LayerNode("sum", 2, 1, np.array([[most, 1]], dtype=name), "linear"),
                LayerNode("out", 1, 1, np.array([[2]], dtype=name)),
            ]
        )
        before = run(g)[-1]
        assert layer_fusion(g).layers_fused == 1
        np.testing.assert_array_equal(g.layers[0].weights, [[2.0 * float(most), 2.0]])
        assert before.any()
        np.testing.assert_array_equal(run(g)[-1], before)

    @pytest.mark.parametrize("name", ["int8", "float16", "float32", "float64", "longdouble"])
    def test_the_product_is_stored_in_double_precision_or_wider(self, name: str) -> None:
        """A product of 1/3 and 1/3 has all digits of a double, and those of a wider type stay."""
        stored = np.dtype("longdouble" if name == "longdouble" else "float64")
        third = np.array([[1]], dtype=name) if name == "int8" else np.ones((1, 1), dtype=name) / 3
        g = SNNGraph(
            layers=[LayerNode("sum", 1, 1, third, "linear"), LayerNode("out", 1, 1, third)]
        )
        assert layer_fusion(g).layers_fused == 1
        assert g.layers[0].weights.dtype == stored
        np.testing.assert_array_equal(g.layers[0].weights, third.astype(stored) ** 2)

    def test_a_linear_last_layer_stays(self) -> None:
        """There is no layer after the last one to multiply it into."""
        g = three_layers()
        g.layers[-1].neuron_type = "linear"
        assert layer_fusion(g).layers_fused == 0
