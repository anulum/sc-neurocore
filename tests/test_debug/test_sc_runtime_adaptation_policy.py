# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestAdaptationPolicy from former test_sc_runtime.py

"""Focused suite: TestAdaptationPolicy from former test_sc_runtime.py."""

from __future__ import annotations

from pathlib import Path

from sc_neurocore.control.sc_runtime import (
    AdaptationPolicy,
    DecorrelatorType,
    RuntimeConfig,
)
from tests.studio_linked_installation import changed_installation, run_in_installation


class TestAdaptationPolicy:
    """Choosing the next runtime configuration."""

    def test_high_scc_doubles_length(self) -> None:
        """A high SCC doubles the bitstream length to 512."""
        policy = AdaptationPolicy(scc_high=0.15)
        config = RuntimeConfig(bitstream_length=256)
        new, trigger = policy.decide(config, {"ema_scc": 0.20})
        assert trigger == "high_scc"
        assert new.bitstream_length == 512

    def test_low_scc_halves_length(self) -> None:
        """A low SCC halves the bitstream length to 256."""
        policy = AdaptationPolicy(scc_low=0.05)
        config = RuntimeConfig(bitstream_length=512)
        new, trigger = policy.decide(config, {"ema_scc": 0.03})
        assert trigger == "low_scc"
        assert new.bitstream_length == 256

    def test_low_scc_floor_at_min(self) -> None:
        """A low SCC at the minimum length changes nothing."""
        policy = AdaptationPolicy(scc_low=0.05, min_length=256)
        config = RuntimeConfig(bitstream_length=256)
        new, trigger = policy.decide(config, {"ema_scc": 0.03})
        assert trigger is None

    def test_high_scc_enables_ecc(self) -> None:
        """A high SCC turns error correction on."""
        policy = AdaptationPolicy(scc_high=0.10, ecc_trigger_length=2048)
        config = RuntimeConfig(bitstream_length=2048)
        new, trigger = policy.decide(config, {"ema_scc": 0.20})
        assert new.ecc_enabled is True

    def test_drift_switches_decorrelator(self) -> None:
        """Drift switches the decorrelator to Sobol."""
        policy = AdaptationPolicy(enable_decorrelator_cascade=False)
        config = RuntimeConfig(decorrelator=DecorrelatorType.LFSR)
        new, trigger = policy.decide(config, {"ema_scc": 0.08, "drift_detected": True})
        assert trigger == "decorrelator_drift"
        assert new.decorrelator == DecorrelatorType.SOBOL

    def test_stable_no_adaptation(self) -> None:
        """Stable metrics change nothing."""
        policy = AdaptationPolicy()
        config = RuntimeConfig(bitstream_length=512)
        new, trigger = policy.decide(config, {"ema_scc": 0.10, "drift_detected": False})
        assert trigger is None

    def test_decorrelator_cascade_lfsr_to_sobol(self) -> None:
        """The cascade steps from LFSR to Sobol."""
        policy = AdaptationPolicy(enable_decorrelator_cascade=True)
        config = RuntimeConfig(decorrelator=DecorrelatorType.LFSR)
        new, trigger = policy.decide(config, {"ema_scc": 0.08, "drift_detected": True})
        assert trigger == "decorrelator_cascade"
        assert new.decorrelator == DecorrelatorType.SOBOL

    def test_decorrelator_cascade_sobol_to_halton(self) -> None:
        """The cascade steps from Sobol to Halton."""
        policy = AdaptationPolicy(enable_decorrelator_cascade=True)
        config = RuntimeConfig(decorrelator=DecorrelatorType.SOBOL)
        new, trigger = policy.decide(config, {"ema_scc": 0.08, "drift_detected": True})
        assert trigger == "decorrelator_cascade"
        assert new.decorrelator == DecorrelatorType.HALTON

    def test_decorrelator_cascade_halton_to_hybrid(self) -> None:
        """The cascade steps from Halton to hybrid."""
        policy = AdaptationPolicy(enable_decorrelator_cascade=True)
        config = RuntimeConfig(decorrelator=DecorrelatorType.HALTON)
        new, trigger = policy.decide(config, {"ema_scc": 0.08, "drift_detected": True})
        assert trigger == "decorrelator_cascade"
        assert new.decorrelator == DecorrelatorType.HYBRID

    def test_decorrelator_cascade_hybrid_stays(self) -> None:
        """The hybrid decorrelator is the top of the cascade."""
        policy = AdaptationPolicy(enable_decorrelator_cascade=True)
        config = RuntimeConfig(decorrelator=DecorrelatorType.HYBRID)
        new, trigger = policy.decide(config, {"ema_scc": 0.08, "drift_detected": True})
        assert trigger is None  # already at top of cascade

    def test_a_decorrelator_missing_from_the_cascade_is_kept(self, tmp_path: Path) -> None:
        """A cascade that fell behind the enumeration changes nothing instead of raising."""
        fault = "DECORRELATOR_CASCADE = [DecorrelatorType.LFSR]\n"
        source = changed_installation(tmp_path, "control/sc_runtime.py", fault)
        script = """
import json
from sc_neurocore.control.sc_runtime import AdaptationPolicy, DecorrelatorType, RuntimeConfig
config = RuntimeConfig(decorrelator=DecorrelatorType.SOBOL)
new, trigger = AdaptationPolicy().decide(config, {"ema_scc": 0.08, "drift_detected": True})
print(json.dumps({"decorrelator": new.decorrelator.name, "trigger": trigger}))
"""
        answer = run_in_installation(source, script)
        assert answer == {"decorrelator": "SOBOL", "trigger": None}

    def test_a_full_length_that_does_not_help_changes_the_random_source(self) -> None:
        """Correlated streams of the greatest length go through the cascade and then rest."""
        policy = AdaptationPolicy(max_length=512)
        config, triggers = RuntimeConfig(bitstream_length=256), []
        for _ in range(6):
            config, trigger = policy.decide(config, {"ema_scc": 0.9, "drift_detected": True})
            triggers.append(trigger)
        assert triggers == ["high_scc", *["decorrelator_cascade"] * 3, None, None]
        assert (config.bitstream_length, config.decorrelator) == (512, DecorrelatorType.HYBRID)

    def test_a_stream_that_is_still_long_keeps_its_check_bits(self) -> None:
        """Error correction ends at the length that started it."""
        policy = AdaptationPolicy(ecc_trigger_length=1024)
        config = RuntimeConfig(bitstream_length=4096, ecc_enabled=True)
        seen = []
        for _ in range(2):
            config, _ = policy.decide(config, {"ema_scc": 0.0})
            seen.append((config.bitstream_length, config.ecc_enabled))
        assert seen == [(2048, True), (1024, False)]
