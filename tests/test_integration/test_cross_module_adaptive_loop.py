# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestAdaptiveLoop from former test_cross_module.py

"""Focused suite: TestAdaptiveLoop from former test_cross_module.py."""

from __future__ import annotations

import numpy as np


class TestAdaptiveLoop:
    """Verify Runtime → Optimizer closed loop."""

    def test_controller_creation(self) -> None:
        """A new adaptive controller has no current report."""
        from sc_neurocore.core.types import HardwareBudget, LayerSpec
        from sc_neurocore.control.adaptive_loop import AdaptiveController

        budget = HardwareBudget(max_luts=500_000, max_power_mw=5000.0)
        layers = [LayerSpec(layer_id="L0", neurons=64, mac_count=100)]
        ctrl = AdaptiveController(budget, layers)
        assert ctrl.current_report is None

    def test_no_drift_no_adaptation(self) -> None:
        """Independent random streams never trigger an adaptation."""
        from sc_neurocore.core.types import HardwareBudget, LayerSpec
        from sc_neurocore.control.adaptive_loop import AdaptiveController

        budget = HardwareBudget(max_luts=500_000, max_power_mw=5000.0)
        layers = [LayerSpec(layer_id="L0", neurons=10, mac_count=10)]
        ctrl = AdaptiveController(budget, layers)

        # Feed uncorrelated bitstreams (no drift)
        rng = np.random.default_rng(42)
        for _ in range(10):
            a = rng.integers(0, 2, size=256).astype(np.float64)
            b = rng.integers(0, 2, size=256).astype(np.float64)
            event = ctrl.step(a, b)
        assert len(ctrl.adaptation_log) == 0

    def test_drift_triggers_adaptation(self) -> None:
        """Identical streams drive the correlation over threshold and trigger an adaptation."""
        from sc_neurocore.core.types import HardwareBudget, LayerSpec
        from sc_neurocore.control.adaptive_loop import AdaptiveController, AdaptiveLoopConfig

        budget = HardwareBudget(max_luts=500_000, max_power_mw=5000.0)
        layers = [LayerSpec(layer_id="L0", neurons=10, mac_count=10)]
        config = AdaptiveLoopConfig(
            drift_threshold=0.05,
            reoptimize_cooldown_s=0.0,
            sa_max_iter=50,
        )
        ctrl = AdaptiveController(budget, layers, config)

        # Use 50%-density pattern so SCC is properly computed (not degenerate)
        rng = np.random.default_rng(42)
        pattern = rng.integers(0, 2, size=256).astype(np.float64)
        for _ in range(100):
            ctrl.step(pattern, pattern)  # identical ⇒ SCC=1.0 ⇒ drift

        assert len(ctrl.adaptation_log) >= 1

    def test_summary(self) -> None:
        """The controller summary names the adaptive controller."""
        from sc_neurocore.core.types import HardwareBudget, LayerSpec
        from sc_neurocore.control.adaptive_loop import AdaptiveController

        budget = HardwareBudget(max_luts=500_000, max_power_mw=5000.0)
        layers = [LayerSpec(layer_id="L0", neurons=10, mac_count=10)]
        ctrl = AdaptiveController(budget, layers)
        s = ctrl.summary()
        assert "AdaptiveController" in s

    def test_cooldown_suppresses_back_to_back_reoptimisation(self) -> None:
        """Within the cooldown a second drift step triggers no new adaptation."""
        from sc_neurocore.core.types import HardwareBudget, LayerSpec
        from sc_neurocore.control.adaptive_loop import (
            AdaptiveController,
            AdaptiveLoopConfig,
        )

        budget = HardwareBudget(max_luts=500_000, max_power_mw=5000.0)
        layers = [LayerSpec(layer_id="L0", neurons=10, mac_count=10)]
        config = AdaptiveLoopConfig(
            drift_threshold=0.05,
            reoptimize_cooldown_s=100.0,
            sa_max_iter=50,
        )
        ctrl = AdaptiveController(budget, layers, config)
        rng = np.random.default_rng(42)
        pattern = rng.integers(0, 2, size=256).astype(np.float64)

        # Drive identical pairs until the first re-optimisation fires...
        first = None
        for _ in range(100):
            event = ctrl.step(pattern, pattern)
            if event is not None:
                first = event
                break
        assert first is not None
        # ...the very next step lands inside the 100 s cooldown window and is
        # suppressed, and the adaptation-rate property stays well defined.
        assert ctrl.step(pattern, pattern) is None
        assert 0.0 <= ctrl.adaptation_rate <= 1.0

    def test_adaptation_rate_is_the_share_of_steps_that_adapted(self) -> None:
        """Every step counts, whether it adapted or not, and no step means a rate of zero."""
        from sc_neurocore.core.types import HardwareBudget, LayerSpec
        from sc_neurocore.control.adaptive_loop import AdaptiveController, AdaptiveLoopConfig

        ctrl = AdaptiveController(
            HardwareBudget(max_luts=500_000, max_power_mw=5000.0),
            [LayerSpec(layer_id="L0", neurons=10, mac_count=10)],
            AdaptiveLoopConfig(drift_threshold=0.05, reoptimize_cooldown_s=0.0, sa_max_iter=5),
        )
        assert ctrl.adaptation_rate == 0.0

        pattern = np.random.default_rng(42).integers(0, 2, size=256).astype(np.float64)
        constant = np.zeros(256)
        streams = [(constant, constant)] * 6 + [(pattern, pattern)] * 4
        adapted = sum(ctrl.step(a, b) is not None for a, b in streams)

        assert 2 <= adapted <= 4
        assert ctrl.adaptation_rate == adapted / 10

    def test_a_budget_that_nothing_fits_keeps_the_configuration(self) -> None:
        """Drift is still recorded, but as an event that changed nothing."""
        from sc_neurocore.core.types import HardwareBudget, LayerSpec
        from sc_neurocore.control.adaptive_loop import AdaptiveController, AdaptiveLoopConfig

        ctrl = AdaptiveController(
            HardwareBudget(max_luts=1, max_power_mw=5000.0),
            [LayerSpec(layer_id="L0", neurons=10, mac_count=10)],
            AdaptiveLoopConfig(drift_threshold=0.05, reoptimize_cooldown_s=0.0, sa_max_iter=5),
        )
        before = ctrl.current_config
        pattern = np.random.default_rng(42).integers(0, 2, size=256).astype(np.float64)
        events = [event for _ in range(4) if (event := ctrl.step(pattern, pattern))]

        assert events
        assert not any(event.config_changed for event in events)
        assert ctrl.current_config is before
        assert ctrl.current_report is None

    def test_a_second_search_that_finds_the_same_changes_nothing(self) -> None:
        """The log is optional, the counters are not, and an equal result is no change."""
        from sc_neurocore.core.types import HardwareBudget, LayerSpec
        from sc_neurocore.control.adaptive_loop import AdaptiveController, AdaptiveLoopConfig

        ctrl = AdaptiveController(
            HardwareBudget(max_luts=500_000, max_power_mw=5000.0),
            [LayerSpec(layer_id="L0", neurons=10, mac_count=10)],
            AdaptiveLoopConfig(
                drift_threshold=0.05,
                reoptimize_cooldown_s=0.0,
                sa_max_iter=20,
                enable_logging=False,
            ),
        )
        pattern = np.random.default_rng(42).integers(0, 2, size=256)
        events = [ctrl.step(pattern, pattern) for _ in range(2)]
        assert [event is not None and event.config_changed for event in events] == [True, False]
        assert ctrl.adaptation_log == []
        assert ctrl.adaptation_rate == 1.0
        assert "2 adaptations" in ctrl.summary()

    def test_the_first_drift_waits_for_no_cooldown(self) -> None:
        """A cooldown longer than the computer runs counts from the first search."""
        from sc_neurocore.core.types import HardwareBudget, LayerSpec
        from sc_neurocore.control.adaptive_loop import AdaptiveController, AdaptiveLoopConfig

        ctrl = AdaptiveController(
            HardwareBudget(max_luts=500_000, max_power_mw=5000.0),
            [LayerSpec(layer_id="L0", neurons=10, mac_count=10)],
            AdaptiveLoopConfig(drift_threshold=0.05, reoptimize_cooldown_s=1e12, sa_max_iter=5),
        )
        pattern = np.random.default_rng(42).integers(0, 2, size=256)
        assert ctrl.step(pattern, pattern) is not None
        assert ctrl.step(pattern, pattern) is None
