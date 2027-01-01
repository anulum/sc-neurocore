# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestOnlineLIFLayer from former test_online_learning.py

"""Focused suite: TestOnlineLIFLayer from former test_online_learning.py."""

from __future__ import annotations

import numpy as np
from sc_neurocore.online_learning.online_trainer import (
    OnlineLIFLayer,
)


class TestOnlineLIFLayer:
    """An online-learning LIF layer."""

    def test_step(self) -> None:
        """A step gives binary spikes per neuron."""
        layer = OnlineLIFLayer(n_inputs=4, n_neurons=8)
        x = np.random.rand(4)
        spikes = layer.step(x)
        assert spikes.shape == (8,)
        assert set(np.unique(spikes)).issubset({0.0, 1.0})

    def test_reset(self) -> None:
        """A reset zeroes the voltages."""
        layer = OnlineLIFLayer(n_inputs=4, n_neurons=8)
        layer.step(np.ones(4))
        layer.reset()
        assert np.allclose(layer._v, 0)

    def test_apply_learning_signal(self) -> None:
        """A learning signal changes the weights."""
        layer = OnlineLIFLayer(n_inputs=4, n_neurons=8, lr=0.1)
        layer.step(np.ones(4))
        w_before = layer.W.copy()
        layer.apply_learning_signal(np.ones(8))
        assert not np.allclose(layer.W, w_before)

    def test_a_neuron_that_fires_learns_from_the_voltage_that_made_it_fire(self) -> None:
        """The distance from the threshold is the one before the reset."""
        layer = OnlineLIFLayer(n_inputs=2, n_neurons=1, lr=1.0)
        layer.W[:] = 1.0 / (1.0 - np.exp(-1.0 / 20.0))
        before = layer.W.copy()
        np.testing.assert_array_equal(layer.step(np.array([1.0, 0.0])), [1.0])
        layer.apply_learning_signal(np.array([0.5]))
        np.testing.assert_allclose(before - layer.W, [[0.5, 0.0]], atol=1e-12)
