# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestPathologyDetection from former test_spike_profiler.py

"""Focused suite: TestPathologyDetection from former test_spike_profiler.py."""

from __future__ import annotations

import numpy as np
from sc_neurocore.profiling.spike_profiler import (
    Severity,
    SpikeProfiler,
)
from tests.spike_profiler_support import (
    _random_spikes,
)


class TestPathologyDetection:
    """Pathologies the spike profiler detects."""

    def test_dead_neurons_critical(self) -> None:
        """Dead neurons critical."""
        p = SpikeProfiler(dead_threshold=0.01)
        # 80% dead neurons (8 out of 10 never fire)
        for _ in range(100):
            spikes = np.zeros(10, dtype=np.int8)
            spikes[0] = 1
            spikes[1] = 1
            p.record_step("h", spikes)
        r = p.report()
        dead_path = [x for x in r.pathologies if x.category == "dead_neurons"]
        assert len(dead_path) >= 1
        assert dead_path[0].severity == Severity.CRITICAL

    def test_dead_neurons_warning(self) -> None:
        """Dead neurons warning."""
        p = SpikeProfiler()
        rng = np.random.RandomState(42)
        for _ in range(100):
            spikes = np.zeros(10, dtype=np.int8)
            # 8 neurons fire normally, 2 are dead = 20%
            spikes[:8] = _random_spikes(8, 0.3, rng)
            p.record_step("h", spikes)
        r = p.report()
        dead_path = [x for x in r.pathologies if x.category == "dead_neurons"]
        assert len(dead_path) >= 1
        assert dead_path[0].severity == Severity.WARNING

    def test_saturated_neurons(self) -> None:
        """Always-firing neurons are reported as saturated."""
        p = SpikeProfiler(saturated_threshold=0.95)
        for _ in range(100):
            spikes = np.ones(10, dtype=np.int8)  # All neurons fire every step
            p.record_step("h", spikes)
        r = p.report()
        sat_path = [x for x in r.pathologies if x.category == "saturated_neurons"]
        assert len(sat_path) >= 1

    def test_silent_network(self) -> None:
        """A silent network is reported as a critical pathology."""
        p = SpikeProfiler()
        for _ in range(20):
            p.record_step("h", np.zeros(10, dtype=np.int8))
        r = p.report()
        silent = [x for x in r.pathologies if x.category == "silent_network"]
        assert len(silent) >= 1
        assert silent[0].severity == Severity.CRITICAL

    def test_voltage_collapse(self) -> None:
        """Collapsed voltages are reported."""
        p = SpikeProfiler()
        for _ in range(20):
            p.record_step("h", np.zeros(5, dtype=np.int8), voltages=np.zeros(5))
        r = p.report()
        collapse = [x for x in r.pathologies if x.category == "voltage_collapse"]
        assert len(collapse) >= 1

    def test_gradient_explosion(self) -> None:
        """Exploding gradients are reported as critical."""
        p = SpikeProfiler(gradient_explosion_ratio=10.0)
        for _ in range(10):
            p.record_step("h", np.ones(5, dtype=np.int8), gradients=np.ones(5) * 0.01)
        # One step with huge gradient
        p.record_step("h", np.ones(5, dtype=np.int8), gradients=np.ones(5) * 1000.0)
        r = p.report()
        explode = [x for x in r.pathologies if x.category == "gradient_explosion"]
        assert len(explode) >= 1
        assert explode[0].severity == Severity.CRITICAL

    def test_gradient_vanishing(self) -> None:
        """A gradient that hardly reaches the first layer, or not at all, is reported."""
        for reaching in (0.001, 0.0):
            p = SpikeProfiler()
            for _ in range(10):
                p.record_step("layer1", np.ones(5), gradients=np.ones(5) * reaching)
                p.record_step("layer2", np.ones(5), gradients=np.ones(5) * 10.0)
            found = [x for x in p.report().pathologies if x.category.startswith("gradient")]
            assert [(x.category, x.layer) for x in found] == [
                ("gradient_vanishing", "layer2→layer1")
            ]

    def test_a_gradient_that_grows_towards_the_input_explodes(self) -> None:
        """The first layer has 10,000 times the gradient of the last one."""
        p = SpikeProfiler()
        for _ in range(10):
            p.record_step("layer1", np.ones(5), gradients=np.ones(5) * 10.0)
            p.record_step("layer2", np.ones(5), gradients=np.ones(5) * 0.001)
        found = [x for x in p.report().pathologies if x.category.startswith("gradient")]
        assert [(x.category, x.layer) for x in found] == [("gradient_explosion", "layer2→layer1")]

    def test_gradients_of_like_size_are_no_finding(self) -> None:
        """Ten times more in one layer is usual, and a layer without gradients does not count."""
        p = SpikeProfiler()
        for _ in range(10):
            p.record_step("layer1", np.ones(5), gradients=np.ones(5) * 0.1)
            p.record_step("layer2", np.ones(5), gradients=np.ones(5))
            p.record_step("layer3", np.ones(5))
        assert not [x for x in p.report().pathologies if x.category.startswith("gradient")]

    def test_healthy_network_no_pathologies(self) -> None:
        """Healthy network no pathologies."""
        p = SpikeProfiler()
        rng = np.random.RandomState(42)
        for _ in range(100):
            p.record_step(
                "h",
                _random_spikes(20, 0.15, rng),
                voltages=rng.randn(20) * 0.3,
            )
        r = p.report()
        critical = [x for x in r.pathologies if x.severity == Severity.CRITICAL]
        assert len(critical) == 0

    def test_a_batch_is_judged_like_its_samples(self) -> None:
        """Thirty-two samples that fire in one step of ten have the rate 0.1 and no finding."""
        p = SpikeProfiler()
        for step in range(200):
            p.record_step("h", np.full((32, 6), step % 10 == 0, dtype=np.int8))
        r = p.report()
        rates = r.layer_stats["h"].firing_rates
        assert rates is not None
        assert rates.tolist() == [0.1] * 6
        assert r.layer_stats["h"].total_spikes == 32 * 6 * 20
        assert r.pathologies == []
        assert "No pathologies detected." in r.summary()

    def test_the_given_thresholds_decide(self) -> None:
        """Rates of 0.2, 0.5 and 0.8 are dead, healthy and saturated for the limits 0.3 and 0.7."""
        p = SpikeProfiler(dead_threshold=0.3, saturated_threshold=0.7)
        for step in range(100):
            p.record_step("h", np.array([step % 10 < 2, step % 10 < 5, step % 10 < 8]))
        r = p.report()
        stats = r.layer_stats["h"]
        assert (stats.dead_neuron_count, stats.saturated_neuron_count) == (1, 1)
        assert {x.category: x.message for x in r.pathologies} == {
            "dead_neurons": "1/3 neurons (33%) fire in less than 30.0% of the steps",
            "saturated_neurons": "1/3 neurons (33%) fire almost every step",
        }

    def test_voltages_that_were_not_recorded_are_no_collapse(self) -> None:
        """Without voltages the report says nothing about them."""
        p = SpikeProfiler()
        for step in range(20):
            p.record_step("h", np.array([step % 2, 1 - step % 2]))
        r = p.report()
        assert r.layer_stats["h"].voltage_samples == 0
        assert r.pathologies == []
