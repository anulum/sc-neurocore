# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the optimiser as a whole

"""The optimiser runs the named passes on a copy and reports what they did."""

from __future__ import annotations

import numpy as np
import pytest

from sc_neurocore.snn_optimizer import OptimizationReport, optimize
from tests.snn_optimizer_support import run, three_layers


class TestOptimize:
    """All passes of the optimiser together."""

    def test_full_pipeline(self) -> None:
        """All passes together keep the output, leave the given network alone and are reported."""
        g = three_layers()
        g.layers[0].weights[[1, 5]] = -1.0
        g.layers[0].weights[3] = g.layers[0].weights[0]
        g.layers[1].neuron_type = "linear"
        spikes = run(g)
        g.layers[0].firing_rates = spikes[0].mean(axis=0)
        g.layers[1].firing_rates = None
        given = g.copy()
        smaller, report = optimize(g)
        assert [r.name for r in report.pass_results] == [
            "dead_neuron_elimination",
            "redundancy_elimination",
            "layer_fusion",
        ]
        assert [layer.n_neurons for layer in smaller.layers] == [report.neurons_after - 2, 2]
        assert report.neurons_after <= 7
        assert spikes[-1].any()
        np.testing.assert_array_equal(run(smaller)[-1], spikes[-1])
        for layer, before in zip(g.layers, given.layers):
            np.testing.assert_array_equal(layer.weights, before.weights)
        summary = report.summary()
        assert f"SNN Optimizer: 120 -> {smaller.total_params} params" in summary
        assert "[layer_fusion] removed 0 neurons, fused 1 layers" in summary

    def test_specific_passes(self) -> None:
        """Only the named passes run, in the given order."""
        names = ["layer_fusion", "dead_neuron_elimination"]
        _, report = optimize(three_layers(), passes=names)
        assert [r.name for r in report.pass_results] == names
        assert optimize(three_layers(), passes=[])[1].pass_results == []

    def test_compression_ratio(self) -> None:
        """A network in which nothing can be saved has a ratio of one."""
        assert optimize(three_layers())[1].compression_ratio == 1.0

    def test_an_unknown_pass_is_refused(self) -> None:
        """A misspelt name is an error that lists the passes, and no pass has run then."""
        with pytest.raises(ValueError, match="unknown optimiser pass 'prune'; choose from dead_"):
            optimize(three_layers(), passes=["layer_fusion", "prune"])

    def test_compression_ratio_of_an_empty_result_is_zero(self) -> None:
        """A result that holds no parameters gives a ratio of 0 instead of dividing by zero."""
        assert OptimizationReport(params_before=120, params_after=0).compression_ratio == 0.0
