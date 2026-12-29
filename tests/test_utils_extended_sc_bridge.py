# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the bridge between state dictionaries and layers

"""Weights move between state dictionaries and the layers of the package."""

from __future__ import annotations

import numpy as np
import pytest

from sc_neurocore.layers.fusion import SCFusionLayer
from sc_neurocore.layers.sc_learning_layer import SCLearningLayer
from sc_neurocore.layers.vectorized_layer import VectorizedSCLayer
from sc_neurocore.utils.model_bridge import (
    SCBridge,
    store_layer_weights,
)


class TestSCBridge:
    """Moving weights between state dictionaries and SC layers."""

    def test_loaded_weights_are_scaled_and_drive_the_layer(self) -> None:
        """The smallest weight becomes 0, the largest 1, and the next answer comes from them."""
        layer = VectorizedSCLayer(n_inputs=3, n_neurons=2, length=64, seed=5)
        SCBridge.load_from_state_dict(
            {"fc1.weight": np.array([[-2.0, -2.0, -2.0], [6.0, 6.0, -2.0]])}, {"fc1": layer}
        )
        np.testing.assert_array_equal(layer.weights, [[0.0, 0.0, 0.0], [1.0, 1.0, 0.0]])
        np.testing.assert_array_equal(layer.forward([1.0, 1.0, 1.0]), [0.0, 2.0])

    def test_load_shape_mismatch(self, caplog: pytest.LogCaptureFixture) -> None:
        """Weights of another shape are reported and not loaded."""
        layer = VectorizedSCLayer(n_inputs=4, n_neurons=3, length=64, seed=5)
        before = layer.weights.copy()
        with caplog.at_level("WARNING", logger="sc_neurocore.utils.model_bridge"):
            SCBridge.load_from_state_dict({"fc1.weight": np.eye(5, 6)}, {"fc1": layer})
        assert "Shape mismatch for fc1. SC: (3, 4), Dict: (5, 6)" in caplog.text
        np.testing.assert_array_equal(layer.weights, before)

    def test_load_missing_key(self, caplog: pytest.LogCaptureFixture) -> None:
        """A layer without weights in the state is reported and keeps its own."""
        layer = VectorizedSCLayer(n_inputs=4, n_neurons=3, length=64, seed=5)
        before = layer.weights.copy()
        with caplog.at_level("DEBUG", logger="sc_neurocore.utils.model_bridge"):
            SCBridge.load_from_state_dict({"other.weight": np.eye(3, 4)}, {"fc1": layer})
        assert "No weights found for fc1" in caplog.text
        np.testing.assert_array_equal(layer.weights, before)

    def test_load_into_a_layer_without_weights(self, caplog: pytest.LogCaptureFixture) -> None:
        """A fusion layer has nothing to load into; that is reported and the rest goes on."""
        fusion = SCFusionLayer(input_dims={"audio": 2}, fusion_weights={"audio": 1.0})
        dense = VectorizedSCLayer(n_inputs=2, n_neurons=1, length=64, seed=5)
        weights = np.array([[1.0, 3.0]])
        with caplog.at_level("WARNING", logger="sc_neurocore.utils.model_bridge"):
            SCBridge.load_from_state_dict(
                {"fusion.weight": weights, "dense.weight": weights},
                {"fusion": fusion, "dense": dense},
            )
        assert "Layer fusion does not have 'weights'" in caplog.text
        np.testing.assert_array_equal(dense.weights, [[0.0, 1.0]])

    def test_export_reads_every_kind_of_layer(self) -> None:
        """A dense layer keeps a matrix, a learning layer keeps its weights in its synapses."""
        dense = VectorizedSCLayer(n_inputs=5, n_neurons=4, length=64, seed=5)
        learning = SCLearningLayer(n_inputs=3, n_neurons=2, length=16)
        state = SCBridge.export_to_numpy({"dense": dense, "stdp": learning})
        assert list(state) == ["dense.weight", "stdp.weight"]
        np.testing.assert_array_equal(state["dense.weight"], dense.weights)
        np.testing.assert_array_equal(state["stdp.weight"], learning.get_weights())
        assert (state["dense.weight"].shape, state["stdp.weight"].shape) == ((4, 5), (2, 3))

    def test_export_empty(self) -> None:
        """Exporting no layers gives an empty state."""
        state = SCBridge.export_to_numpy({})
        assert state == {}

    def test_export_leaves_out_a_layer_without_weights(self) -> None:
        """Of two layers only the dense one has something to export."""
        fusion = SCFusionLayer(input_dims={"audio": 2}, fusion_weights={"audio": 1.0})
        dense = VectorizedSCLayer(n_inputs=2, n_neurons=1, length=8)
        state = SCBridge.export_to_numpy({"fusion": fusion, "dense": dense})
        assert list(state) == ["dense.weight"]

    def test_a_learning_layer_takes_and_gives_its_weights(self) -> None:
        """The weights of the synapses are those of the state, scaled to [0, 1]."""
        layer = SCLearningLayer(n_inputs=3, n_neurons=2, length=16)
        weights = np.array([[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]])
        SCBridge.load_from_state_dict({"stdp.weight": weights}, {"stdp": layer})
        state = SCBridge.export_to_numpy({"stdp": layer})
        np.testing.assert_allclose(state["stdp.weight"], weights / 5.0)
        assert not hasattr(layer, "weights")

    def test_a_sparse_layer_gives_its_weights_and_keeps_its_connections(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Scaled weights of a state would connect every neuron, so they are not loaded."""
        layer = VectorizedSCLayer(4, 3, length=64, sparse=True, connectivity=0.5, seed=1)
        before = layer.weights_csr.toarray()
        state = SCBridge.export_to_numpy({"sparse": layer})
        np.testing.assert_array_equal(state["sparse.weight"], before)
        with caplog.at_level("WARNING", logger="sc_neurocore.utils.model_bridge"):
            SCBridge.load_from_state_dict(state, {"sparse": layer})
        assert "does not have 'weights'" in caplog.text
        np.testing.assert_array_equal(layer.weights_csr.toarray(), before)

    def test_weights_of_another_shape_are_not_stored(self) -> None:
        """A row for all neurons is no matrix of the layer, and a layer may have no weights."""
        layer = VectorizedSCLayer(n_inputs=3, n_neurons=2, length=64)
        before = layer.weights.copy()
        with pytest.raises(ValueError, match=r"\(3,\) do not fit a layer with weights of shape"):
            store_layer_weights(layer, np.ones(3))
        np.testing.assert_array_equal(layer.weights, before)
        fusion = SCFusionLayer(input_dims={"audio": 2}, fusion_weights={"audio": 1.0})
        with pytest.raises(ValueError, match="do not fit a layer with none"):
            store_layer_weights(fusion, np.ones((2, 3)))
