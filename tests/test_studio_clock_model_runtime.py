# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Simulation clocks across backend admission and state recording

"""Verify the physical sample clock at public simulation boundaries."""

from __future__ import annotations

import numpy as np
import pytest

from sc_neurocore.neurons.models.jansen_rit import JansenRitUnit
from sc_neurocore.studio.model_run_contract import ModelSimulationFailure
from sc_neurocore.studio.models import simulate_model


def test_native_seconds_survive_batch_fallback() -> None:
    """Match the Python trajectory when the optional batch lane cannot run Jansen–Rit."""
    model = JansenRitUnit()
    expected = []
    for _ in range(3):
        model.step(0.125)
        expected.append(model.y0)
    result = simulate_model("JansenRitUnit", duration=0.3, current=0.125)
    receipt = result["effective_inputs"]
    assert receipt["backend"] == "python"
    assert receipt["dt"] == model.dt == 0.0001
    assert receipt["step_ms"] == result["dt"] == 0.1
    assert result["n_steps"] == 3
    assert result["raw"]["drive"] == [0.125] * 3
    assert result["raw"]["states"]["y0"] == pytest.approx(expected, abs=1e-15)
    assert result["final_state"]["y0"] == expected[-1]


def test_large_cable_keeps_both_snapshots_and_the_full_drive() -> None:
    """Record only the endpoints of a cable too large for the per-step state budget."""
    # With no axial coupling, only the driven distal compartment changes.
    # dt = tau means half the distance to the steady voltage closes per step.
    result = simulate_model(
        "RallCableNeuron",
        {"n_comp": 2048, "g_ratio": 0.0, "tau_m": 0.25},
        dt=0.25,
        duration=250.0,
        current=-1.0,
    )
    assert result["n_steps"] == 1000
    assert result["initial_state"]["v"] == [-65.0] * 2048
    assert result["final_state"]["v"] == [-65.0] * 2047 + [-66.0]
    assert result["spikes"] == []
    raw = result["raw"]
    assert raw["dt"] == 0.25
    assert raw["drive"] == [-1.0] * 1000
    assert raw["vector_states"] == {}
    assert raw["vector_snapshots_only"] == ["v"]
    assert result["effective_inputs"]["state_recording"] == {
        "recorded": [],
        "excluded": [
            {"name": "v", "reason": "vector recorded in snapshots only (raw element budget)"}
        ],
    }


@pytest.mark.parametrize(("compartments", "label"), [(1, "state"), (2048, "final state")])
def test_distal_voltage_overflow_has_the_same_time_at_either_recording_depth(
    compartments: int, label: str
) -> None:
    """Catch the last ramp step even when the cable only has endpoint snapshots."""
    # Each uncoupled distal displacement satisfies d[k] = (d[k-1] + I[k]) / 2.
    # Adding it to the resting voltage first exceeds float64 at sample 1000.
    with (
        np.errstate(over="warn"),
        pytest.warns(RuntimeWarning, match="overflow encountered in add"),
        pytest.raises(ModelSimulationFailure) as caught,
    ):
        simulate_model(
            "RallCableNeuron",
            {"n_comp": compartments, "g_ratio": 0.0, "tau_m": 0.25, "v_rest": -1e308},
            dt=0.25,
            duration=250.0,
            protocol="ramp",
            current=-7.99e307,
        )
    failure = caught.value
    assert failure.model == "RallCableNeuron"
    assert failure.backend == "python"
    assert failure.step == 999
    assert failure.time_ms == 249.75
    assert failure.diagnostic == f"{label} 'v' became non-finite"
