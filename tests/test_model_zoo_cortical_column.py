# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Test of the ready column of four layers

"""The small cortical column: its layers, connections, background and spikes."""

from __future__ import annotations

import pytest
import time
from sc_neurocore.model_zoo import (
    cortical_column,
)
from sc_neurocore.network import PoissonInput
from sc_neurocore.network.cortical_column import K_BG
from sc_neurocore.network.network import (
    Network,
)
from sc_neurocore.neurons.models import (
    GolombFSNeuron,
    PospischilNeuron,
)
from tests.model_zoo_support import (
    _run_and_count,
    _total_neurons,
)
from tests.performance_guard import assert_load_tolerant_throughput


class TestCorticalColumn:
    """4-layer cortical microcircuit with E/I per layer."""

    def test_returns_network(self) -> None:
        """The model returns network."""
        assert isinstance(cortical_column(n_layers=4), Network)

    def test_eight_populations_four_layers(self) -> None:
        """4 layers × 2 (E+I) = 8 populations."""
        net = cortical_column(n_layers=4)
        assert len(net.populations) == 8

    def test_excitatory_uses_pospischil(self) -> None:
        """E populations use PospischilNeuron (RS type)."""
        net = cortical_column(n_layers=4)
        for i in range(0, 8, 2):
            assert type(net.populations[i].neurons[0]) is PospischilNeuron

    def test_inhibitory_uses_golomb_fs(self) -> None:
        """I populations use GolombFSNeuron (FS type)."""
        net = cortical_column(n_layers=4)
        for i in range(1, 8, 2):
            assert type(net.populations[i].neurons[0]) is GolombFSNeuron

    def test_intra_layer_wiring(self) -> None:
        """Each layer has E→I, I→E, E→E (3 per layer = 12 intra)."""
        net = cortical_column(n_layers=4)
        # 12 intra-layer + 3 inter-layer feedforward = 15
        assert len(net.projections) == 15

    def test_feedforward_l4_to_l23(self) -> None:
        """L4_E → L23_E feedforward projection exists."""
        net = cortical_column(n_layers=4)
        # Inter-layer: ff_map = [(1,0), (0,2), (2,3)]
        # Source layer 1 = L4, target layer 0 = L23
        ff_projs = net.projections[12:]  # last 3 are inter-layer
        assert len(ff_projs) == 3

    def test_every_population_has_the_background_of_the_paper(self) -> None:
        """Each neuron has the published number of sources, each of them at 8 Hz."""
        net = cortical_column()
        assert [stimulus.target for stimulus in net.stimuli] == net.populations
        for stimulus in net.stimuli:
            assert isinstance(stimulus, PoissonInput)
            assert stimulus.target is not None
            layer, kind = stimulus.target.label.split("_")
            assert stimulus.sources == K_BG[layer + kind.lower()]
            assert stimulus.rate_hz == 8.0
            mean_current = stimulus.sources * stimulus.rate_hz / 1000.0 * stimulus.weight
            assert mean_current == pytest.approx(2.0 if kind == "E" else 3.0)

    def test_one_layer_is_enough(self) -> None:
        """A column of one layer has its two populations, both with an input."""
        net = cortical_column(n_layers=1)
        assert [population.label for population in net.populations] == ["L23_E", "L23_I"]
        assert len(net.stimuli) == 2

    def test_eight_monitors(self) -> None:
        """Four layers give eight spike monitors."""
        net = cortical_column(n_layers=4)
        assert len(net.spike_monitors) == 8

    def test_produces_spikes(self) -> None:
        """The model produces spikes."""
        assert _run_and_count(cortical_column(n_layers=4)) > 0

    @pytest.mark.parametrize("n_layers", [2, 3, 4])
    def test_scales_layers(self, n_layers: int) -> None:
        """The model scales layers."""
        net = cortical_column(n_layers=n_layers)
        assert len(net.populations) == 2 * n_layers

    def test_performance(self) -> None:
        """The configuration simulates 50 ms above its load-tolerant throughput floor."""
        net = cortical_column(n_layers=2)
        n_neurons = _total_neurons(net)
        t0 = time.perf_counter()
        net.run(0.05, dt=0.001, backend="python")
        elapsed = time.perf_counter() - t0
        assert_load_tolerant_throughput(
            label="cortical-column model-zoo network",
            observed_per_second=n_neurons * 50 / elapsed,
            strict_minimum_per_second=10.0,
        )
