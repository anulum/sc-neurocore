# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the description of a network for the optimiser

"""A network counts its parameters and neurons, and a copy of it stands alone."""

from __future__ import annotations

import numpy as np

from tests.snn_optimizer_support import three_layers


class TestSNNGraph:
    """The SNN graph description."""

    def test_total_params(self) -> None:
        """The parameter count sums every weight matrix."""
        assert three_layers().total_params == 80 + 32 + 8

    def test_total_neurons(self) -> None:
        """The neuron count sums every layer."""
        assert three_layers().total_neurons == 14

    def test_copy(self) -> None:
        """A copy shares neither weights nor firing rates with the original."""
        g = three_layers()
        g.layers[1].firing_rates = None
        c = g.copy()
        c.layers[0].weights[0, 0] = 999
        rates = c.layers[0].firing_rates
        assert rates is not None
        rates[0] = 999
        assert c.layers[1].firing_rates is None
        original = three_layers().layers[0]
        np.testing.assert_array_equal(g.layers[0].weights, original.weights)
        np.testing.assert_array_equal(g.layers[0].firing_rates, original.firing_rates)
