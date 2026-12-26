# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestInstantaneousRate from former test_viz_plots.py

"""Focused suite: TestInstantaneousRate from former test_viz_plots.py."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from sc_neurocore.network.monitor import StateMonitor
    from sc_neurocore.network.network import Network
    from sc_neurocore.network.projection import Projection

from tests.viz_plots_support import (
    Population,
    SpikeMonitor,
    np,
    plots,
    pytest,
)
from tests.viz_plots_support import small_network as small_network


class TestInstantaneousRate:
    """The instantaneous-rate plot."""

    def test_returns_axes(
        self, small_network: tuple[Network, SpikeMonitor, StateMonitor, Projection]
    ) -> None:
        """The instantaneous-rate plot of one neuron returns a value (the check is that it is not None)."""
        _, sm, _, _ = small_network
        ax = plots.instantaneous_rate_plot(sm, neuron_id=0, sigma_ms=10)
        assert ax is not None

    @pytest.mark.parametrize("last", [0, 5, 159, 400])
    def test_a_short_run_is_drawn_step_by_step(self, last: int) -> None:
        """A run that is shorter than the kernel of 161 steps has one point for each step."""
        monitor = SpikeMonitor(Population("LapicqueNeuron", 1))
        monitor.record_event(0, last)
        line = plots.instantaneous_rate_plot(monitor, neuron_id=0, sigma_ms=20).lines[-1]
        steps, rate = line.get_data()
        assert steps.tolist() == list(range(last + 1))
        kernel = np.exp(-0.5 * (np.arange(-80, 81) / 20) ** 2)
        assert rate[::-1][:81] == pytest.approx(kernel[80:][: last + 1] / kernel.sum())
        assert not rate[: max(last - 80, 0)].any()
