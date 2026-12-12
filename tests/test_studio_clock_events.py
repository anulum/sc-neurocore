# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Discrete events and continuous model readouts

"""Compare Studio event times with the observables returned by catalogue steps."""

from __future__ import annotations

import numpy as np
import pytest

from sc_neurocore.neurons import models
from sc_neurocore.neurons.models.astrocyte_adapter import AstrocyteNeuron
from sc_neurocore.neurons.models.clif import ComplementaryLIFNeuron
from sc_neurocore.neurons.models.gated_lif import GatedLIFNeuron
from sc_neurocore.neurons.models.leaky_compete_fire import LeakyCompeteFireNeuron
from sc_neurocore.studio.models import simulate_model
from sc_neurocore.studio.replay_pack import build_replay_pack, replay_pack


@pytest.mark.parametrize("current", [0.0, 15.0])
def test_competing_units_report_one_event_per_active_sample(current: float) -> None:
    """Do not count silent vectors or duplicate the time of simultaneous winners."""
    request = {
        "name": "LeakyCompeteFireNeuron",
        "protocol": "step",
        "current": current,
        "duration": 10.0,
    }
    result = simulate_model(
        "LeakyCompeteFireNeuron", protocol="step", current=current, duration=10.0
    )
    reference = LeakyCompeteFireNeuron()
    drive = [0.0] * 2 + [current] * 6 + [0.0] * 2
    assert result["raw"]["drive"] == drive
    flags = [reference.step(sample) for sample in drive]
    events = [index for index, units in enumerate(flags) if any(units)]
    if current:
        assert 0 < len(events) < len(flags)
        assert any(sum(units) > 1 for units in flags)
    else:
        assert flags == [[0, 0, 0, 0]] * 10
    assert result["spikes"] == result["raw"]["spike_indices"] == events
    assert result["raw"]["spike_times_ms"] == [(i + 1) * reference.dt for i in events]
    assert result["spike_count"] == len(events)
    assert result["stats"]["rate_hz"] == len(events) * 100
    assert result["final_state"]["v"] == reference.v
    pack = build_replay_pack(request)
    assert pack["expectation"]["spikes"] == events
    assert replay_pack(pack)["verdict"] == "match"


@pytest.mark.parametrize(
    ("name", "state", "step_ms"),
    [
        ("JansenRitUnit", "y1", 0.1),
        ("WongWangUnit", "s1", 0.1),
        ("AstrocyteModel", "ca", 10.0),
        ("ThresholdLinearRateNeuron", "r", 0.1),
        ("SigmoidRateNeuron", "r", 0.1),
        ("WilsonCowanUnit", "e", 0.1),
        ("WendlingNeuron", "y1", 0.001),
        ("AmariNeuralField", "u", 0.5),
        ("ErmentroutKopellPopulation", "r", 0.01),
        ("LarterBreakspearNeuron", "v", 0.01),
        ("SCDecoupledAdaptationIonMassNeuron", "v", 0.01),
    ],
)
def test_continuous_readouts_keep_state_without_firing(
    name: str, state: str, step_ms: float
) -> None:
    """A nonzero voltage, rate pair, or calcium concentration is not a spike flag."""
    params = {"sigma": 0.0} if name == "WongWangUnit" else {}
    reference = getattr(models, name)(**params)
    observed = []
    for _ in range(5):
        output = reference.step(1.0)
        observed.append(np.copy(getattr(reference, state)))
    assert np.any(output)
    # Both 1.0-valued transfer functions and rate pairs would pass a truthiness check.
    for fast in (False, True):
        result = simulate_model(name, params, current=1.0, duration=5 * step_ms, use_fast_path=fast)
        assert result["n_steps"] == 5
        assert result["spikes"] == result["raw"]["spike_indices"] == []
        assert result["spike_count"] == result["stats"]["rate_hz"] == 0
        assert result["stats"]["isi_mean_ms"] is None
        assert result["raw"]["spike_times_ms"] == []
        traces = result["raw"]["vector_states" if state == "u" else "states"]
        np.testing.assert_array_equal(traces[state], observed)
    pack = build_replay_pack(
        {"name": name, "params": params, "current": 1.0, "duration": 5 * step_ms}
    )
    assert pack["expectation"]["spikes"] == []
    replay = replay_pack(pack)
    assert replay["verdict"] == "match"
    assert replay["observed"]["spikes"] == []


def test_binary_release_adapter_preserves_its_threshold_and_seconds_clock() -> None:
    """The thresholded astrocyte reports discrete releases with a ten millisecond period."""
    reference = AstrocyteNeuron(ca_threshold=0.0)
    events = [i for i in range(5) if reference.step(1.0)]
    assert events == list(range(5))
    result = simulate_model("AstrocyteNeuron", {"ca_threshold": 0.0}, current=1.0, duration=50.0)
    assert result["raw"]["spike_indices"] == events
    assert result["raw"]["spike_times_ms"] == [10, 20, 30, 40, 50]
    assert result["stats"]["rate_hz"] == 100.0


def test_binary_gate_preserves_individual_spikes_across_dispatch() -> None:
    """Check the Python and default runtime against a direct subthreshold drive train."""
    reference = GatedLIFNeuron()
    events = [i for i in range(10) if reference.step(0.6)]
    assert 0 < len(events) < 10
    for fast in (False, True):
        result = simulate_model("GatedLIFNeuron", current=0.6, duration=10.0, use_fast_path=fast)
        assert result["spikes"] == result["raw"]["spike_indices"] == events
        assert result["raw"]["spike_times_ms"] == [i + 1 for i in events]
        assert result["spike_count"] == len(events)
        assert result["stats"]["rate_hz"] == 100 * len(events)


def test_negative_threshold_crossings_are_discrete_events() -> None:
    """Retain negative spikes from the complementary LIF model on both dispatch paths."""
    reference = ComplementaryLIFNeuron()
    flags = [reference.step(-0.6) for _ in range(10)]
    assert set(flags) == {0, -1}
    events = [index for index, flag in enumerate(flags) if flag == -1]
    for fast in (False, True):
        result = simulate_model(
            "ComplementaryLIFNeuron", current=-0.6, duration=10.0, use_fast_path=fast
        )
        assert result["raw"]["spike_indices"] == events
        assert result["raw"]["spike_times_ms"] == [i + 1 for i in events]
