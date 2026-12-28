# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - Studio analysis firing classifier

"""Focused suite: TestFiringClassifier from former test_studio_analysis.py."""

from __future__ import annotations

import pytest

from sc_neurocore.studio.models import simulate_model
from sc_neurocore.studio.network_graph import create_population, simulate_graph
from tests.studio_analysis_support import (
    classify_firing_pattern,
)


class TestFiringClassifier:
    """Classification of firing patterns."""

    def test_silent(self) -> None:
        """No spikes are classed as silent."""
        r = classify_firing_pattern([], 1000, 0.1)
        assert r["pattern"] == "silent"

    def test_tonic(self) -> None:
        """Regular spikes are classed as tonic."""
        spikes = list(range(100, 1000, 100))
        r = classify_firing_pattern(spikes, 1000, 0.1)
        assert r["pattern"] == "tonic"

    def test_single_spike(self) -> None:
        """One spike is classed as a single spike."""
        r = classify_firing_pattern([500], 1000, 0.1)
        assert r["pattern"] == "single_spike"


@pytest.mark.parametrize("dt", [1.0, 1e155, 1e-165], ids=["ordinary", "large-clock", "small-clock"])
def test_sinusoidal_catalogue_bursts_report_relative_variability_and_physical_gaps(
    dt: float,
) -> None:
    """Preserve burst classification when the whole drive clock is rescaled."""
    trace = simulate_model(
        "GatedLIFNeuron",
        param_overrides={"gate_v": 0.95},
        dt=dt,
        duration=200.0 * dt,
        current=0.4,
        protocol="sine",
        frequency_hz=30.0 / dt,
        use_fast_path=False,
    )
    assert trace["spikes"] == [6, 8, 11, 44, 48, 78, 110, 114, 144, 177, 181]
    pattern = classify_firing_pattern(trace["spikes"], trace["n_steps"], trace["dt"])
    assert pattern["pattern"] == "bursting"
    assert pattern["isi_cv"] == 0.808
    assert pattern["burst_isi_ms"] == pytest.approx(3.4 * dt, rel=1e-12, abs=0.0)
    assert pattern["inter_burst_ms"] == pytest.approx(31.6 * dt, rel=1e-12, abs=0.0)


@pytest.mark.parametrize(
    ("model", "current", "duration", "expected", "cv"),
    [
        ("GatedLIFNeuron", 0.0, 2.0, "silent", None),
        ("GatedLIFNeuron", 2.0, 1.0, "single_spike", None),
        ("AdaptiveThresholdIFNeuron", 30.0, 150.0, "adapting", 0.186),
        ("HodgkinHuxleyNeuron", 30.0, 150.0, "chaotic", 0.872),
    ],
    ids=["silence", "single-event", "adaptation", "irregular-gap"],
)
def test_classify_observed_catalogue_runs(
    model: str, current: float, duration: float, expected: str, cv: float | None
) -> None:
    """Classify authentic silent, single, adapting and highly variable responses."""
    trace = simulate_model(model, current=current, duration=duration, use_fast_path=False)
    pattern = classify_firing_pattern(trace["spikes"], trace["n_steps"], trace["dt"])
    assert pattern["pattern"] == expected
    assert pattern.get("isi_cv") == cv


def test_a_live_graph_raster_with_coincident_events_has_no_zero_length_burst() -> None:
    """Do not interpret simultaneous observed events as a finite burst period."""
    populations = [
        create_population(
            label=label,
            count=1,
            model="GatedLIFNeuron",
            params={"gate_v": 1.0},
            drive={"kind": "constant", "current": current},
        )
        for label, current in (("slower", 0.35), ("faster", 0.4))
    ]
    result = simulate_graph(
        {"populations": populations, "projections": [], "duration": 15.0, "dt": 1.0}
    )
    assert result["success"] is True
    spike_steps = sorted(
        step for population in result["populations"] for step in population["events"]["step"]
    )
    assert spike_steps == [2, 2, 4, 5, 7, 8, 9, 11, 12, 14, 14]
    pattern = classify_firing_pattern(spike_steps, result["n_steps"], result["dt"])
    assert pattern["pattern"] == "chaotic"
    assert "burst_isi_ms" not in pattern
