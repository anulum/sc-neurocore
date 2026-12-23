# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio examples run and show what their texts say

"""Every curated example runs through the service, and its text describes the result.

Two examples once named a model that the service does not have or cannot time,
and a third promised irregular spikes and gave none. Each example is therefore
read and run here through the public routes, with exactly the inputs it carries.
"""

from __future__ import annotations

import math
from itertools import pairwise
from typing import TYPE_CHECKING, Any

import pytest

from sc_neurocore.neurons.models.chialvo_map import ChialvoMapNeuron
from sc_neurocore.studio.presets import list_presets
from tests.studio_endpoints_support import client as client

if TYPE_CHECKING:
    from starlette.testclient import TestClient


def _run(client: TestClient, preset_id: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """Read one example and run it with the inputs that it states.

    Parameters
    ----------
    client : TestClient
        Client of the real Studio service.
    preset_id : str
        Identifier of the example.

    Returns
    -------
    tuple of (dict[str, Any], dict[str, Any])
        The served example and the service's answer to its run.
    """
    served = client.get(f"/api/presets/{preset_id}")
    assert served.status_code == 200, served.text
    example: dict[str, Any] = served.json()
    inputs = {key: example[key] for key in ("current", "duration", "protocol")}
    if example["mode"] == "model":
        route = "/api/models/simulate"
        inputs |= {"model_name": example["model_name"], "params": example.get("params", {})}
    else:
        route = "/api/simulate"
        fields = ("equations", "threshold", "reset", "params", "init", "dt")
        inputs |= {key: example[key] for key in fields}
    answer = client.post(route, json=inputs)
    assert answer.status_code == 200, answer.text
    result: dict[str, Any] = answer.json()
    return example, result


def _intervals(result: dict[str, Any]) -> list[int]:
    """Return the steps between neighbouring spikes of a run."""
    return [later - earlier for earlier, later in pairwise(result["spikes"])]


@pytest.mark.parametrize("preset_id", [row["id"] for row in list_presets()])
def test_an_example_runs_with_its_own_inputs(client: TestClient, preset_id: str) -> None:
    """The experiment that ran has the duration and the drive which the example names."""
    example, result = _run(client, preset_id)

    experiment = result["experiment"]
    assert experiment["steps"]["duration_requested_ms"] == example["duration"]
    assert experiment["protocol"]["kind"] == example["protocol"]
    assert max(result["current_trace"], key=abs) == pytest.approx(example["current"], rel=0.01)


def test_a_rising_input_crosses_the_threshold_and_then_shortens_the_intervals(
    client: TestClient,
) -> None:
    """The threshold example is silent first and then fires ever faster."""
    _, result = _run(client, "threshold")

    intervals = _intervals(result)
    assert result["spikes"][0] > result["n_steps"] / 2
    assert len(intervals) >= 3
    assert all(later < earlier for earlier, later in pairwise(intervals))


def test_the_adapting_neuron_slows_down(client: TestClient) -> None:
    """The first interval of the adaptation example is the shortest one."""
    _, result = _run(client, "adaptation")

    intervals = _intervals(result)
    assert intervals[0] == min(intervals) < intervals[-1]


def test_the_resonator_rings_at_its_own_frequency_without_a_spike(client: TestClient) -> None:
    """The ringing after the step has the frequency of the linear membrane's closed form."""
    example, result = _run(client, "resonance")
    p: dict[str, float] = example["params"]
    # dv/dt = -g_L v - g_w w + I and dw/dt = (v - w) / tau_w, with v from rest.
    damping = (p["g_L"] + 1 / p["tau_w"]) / 2
    own = math.sqrt((p["g_L"] + p["g_w"]) / p["tau_w"] - damping**2)  # radians per ms

    drive, voltage = result["raw"]["drive"], result["raw"]["states"]["v"]
    on = next(i for i, value in enumerate(drive) if value > 0)
    level = p["E_L"] + example["current"] / (p["g_L"] + p["g_w"])
    rises = [i for i in range(on, on + 2500) if voltage[i] < level <= voltage[i + 1]]

    assert result["spike_count"] == 0
    assert len(rises) >= 3
    period = (rises[-1] - rises[0]) / (len(rises) - 1) * result["dt"]
    assert period == pytest.approx(2 * math.pi / own, rel=0.02)
    assert 1000 / period == pytest.approx(16, abs=0.5)

    def gain(omega: float) -> float:
        """Return the voltage amplitude for a sine input of size one."""
        slow = 1 + 1j * omega * p["tau_w"]
        return abs(slow / ((p["g_L"] + 1j * omega) * slow + p["g_w"]))

    assert gain(own) > 5 * gain(0.0)


def test_the_chaotic_map_spikes_irregularly_and_forgets_its_start(client: TestClient) -> None:
    """The example's parameters give a wide interval spread; the model's own do not."""
    example, result = _run(client, "chaos")
    inputs = {key: example[key] for key in ("model_name", "current", "duration", "protocol")}
    regular = client.post("/api/models/simulate", json=inputs).json()

    intervals = _intervals(result)
    assert len(intervals) > 100
    assert max(intervals) > 1.5 * min(intervals)
    assert len(set(intervals)) > 10
    assert len(set(_intervals(regular)[5:])) == 2

    one, other = (ChialvoMapNeuron(x=x, **example["params"]) for x in (0.0, 1e-9))
    apart = 0.0
    for _ in range(1000):
        one.step(example["current"])
        other.step(example["current"])
        apart = max(apart, abs(one.x - other.x))
    assert apart > 0.5


def test_the_hardware_neuron_fires_on_whole_milliseconds(client: TestClient) -> None:
    """One step is one millisecond, and a constant input gives one single interval."""
    _, result = _run(client, "hardware_spinnaker")

    assert result["dt"] == 1.0
    assert result["spike_count"] >= 10
    assert len(set(_intervals(result))) == 1
