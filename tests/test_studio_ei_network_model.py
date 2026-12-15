# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — the Studio E-I network is the Brunel-style model its page describes

"""Physics of the Studio's balanced E-I network, on both implementations.

The network had delta-synapse jumps multiplied by the step size and a single
external input per neuron, so no setting reachable from the Studio produced a
spike. These tests pin the model instead of numbers: threshold drive from the
external inputs, silence below it, rates independent of the step size, and a
mean rate that counts silent time. Each runs on the NumPy implementation and,
when the engine is installed, on the Rust one.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from starlette.testclient import TestClient

from sc_neurocore.studio import network
from sc_neurocore.studio.app import create_app
from sc_neurocore.studio.platform import StudioRuntimeSettings

Simulator = Callable[..., dict[str, Any]]


def _numpy(**kwargs: Any) -> dict[str, Any]:
    return network._simulate_numpy(**_arguments(kwargs))


def _rust(**kwargs: Any) -> dict[str, Any]:
    try:
        return network._simulate_rust(**_arguments(kwargs))
    except ImportError:
        pytest.skip("Rust E-I network engine not installed")


def _arguments(overrides: dict[str, Any]) -> dict[str, Any]:
    arguments: dict[str, Any] = {
        "n_exc": 80,
        "n_inh": 20,
        "w_ee": 0.1,
        "w_ei": 0.4,
        "w_ie": 0.1,
        "w_ii": 0.4,
        "p_conn": 0.2,
        "ext_rate": network.DEFAULT_EXTERNAL_RATE_HZ,
        "duration": 500.0,
        "dt": 0.1,
    }
    arguments.update(overrides)
    return arguments


BACKENDS = pytest.mark.parametrize("simulate", (_numpy, _rust), ids=("numpy", "rust"))


@pytest.mark.parametrize(
    ("duration", "steps"),
    ((0.29999999999999993, 2), (0.3, 3), (0.30000000000000004, 3), (0.7, 7)),
)
def test_public_network_and_http_agree_on_complete_decimal_steps(
    duration: float, steps: int, tmp_path: Path
) -> None:
    """Verify the duration boundary through the public simulator and HTTP route."""
    result = network.simulate_ei_network(
        n_exc=10, n_inh=5, duration=duration, dt=0.1, ext_rate=600.0
    )
    with TestClient(
        create_app(StudioRuntimeSettings(job_root_path=str(tmp_path / "jobs"))),
        base_url="http://127.0.0.1",
        client=("127.0.0.1", 49150),
    ) as client:
        response = client.post(
            "/api/network/ei",
            json={"n_exc": 10, "n_inh": 5, "duration": duration, "dt": 0.1, "ext_rate": 600.0},
            headers={"sec-fetch-site": "same-origin"},
        )
    assert response.status_code == 200, response.text
    assert response.json() == result
    assert result["rate_time"] == [index * 0.1 for index in range(steps)]
    assert len(result["exc_rates"]) == len(result["inh_rates"]) == steps
    assert len(result["spike_times"]) == result["n_spikes"]
    assert all(time in result["rate_time"] for time in result["spike_times"])


def test_public_rate_grid_preserves_only_completed_bins() -> None:
    """Keep every completed bin when the final step cannot fill another bin."""
    result = network.simulate_ei_network(n_exc=10, n_inh=5, duration=20.1, dt=0.1)
    assert result["rate_time"] == [index * 2 * 0.1 for index in range(100)]
    assert len(result["exc_rates"]) == len(result["inh_rates"]) == 100


@pytest.mark.parametrize(("duration", "dt"), ((float("nan"), 0.1), (1.0, 0.0), (1.0, float("inf"))))
def test_public_network_refuses_an_invalid_clock(duration: float, dt: float) -> None:
    """Refuse a clock that cannot describe a finite simulation."""
    with pytest.raises(ValueError, match="dt must be finite and positive"):
        network.simulate_ei_network(duration=duration, dt=dt)


def test_external_drive_constants_give_a_threshold_inside_the_slider_range() -> None:
    """Keep the declared external-drive threshold within the offered control range."""
    threshold_gap_mv = 15.0  # -50 mV threshold, -65 mV rest
    tau_m_s = 0.020
    threshold_rate = threshold_gap_mv / (
        network.EXTERNAL_WEIGHT_MV * network.EXTERNAL_SYNAPSES * tau_m_s
    )
    assert threshold_rate == pytest.approx(9.375)
    assert threshold_rate < network.DEFAULT_EXTERNAL_RATE_HZ


@BACKENDS
def test_default_network_fires_at_the_rate_the_drive_predicts(simulate: Simulator) -> None:
    # Mean drive 0.1 mV x 800 x 12 Hz x 20 ms = 19.2 mV against a 15 mV gap:
    # a lone neuron fires every 20 ms x ln(19.2 / 4.2) + 2 ms, about 31 Hz, and
    # the default weights (g = 4, four excitatory inputs per inhibitory one)
    # cancel on average.
    """Check default excitatory and inhibitory firing against the expected rate range."""
    result = simulate()
    assert 20.0 < result["mean_exc_rate"] < 45.0
    assert 20.0 < result["mean_inh_rate"] < 45.0


@BACKENDS
def test_drive_well_below_threshold_is_silent(simulate: Simulator) -> None:
    """Retain silence when the external drive remains well below threshold."""
    assert simulate(ext_rate=2.0)["n_spikes"] == 0


@BACKENDS
def test_rate_grows_with_the_external_drive(simulate: Simulator) -> None:
    """Preserve the increase in firing rate as the external drive grows."""
    rates = [simulate(ext_rate=rate)["mean_exc_rate"] for rate in (5.0, 10.0, 15.0, 25.0)]
    assert rates == sorted(rates)
    assert rates[-1] > rates[1] > 0.0


@BACKENDS
def test_rate_does_not_depend_on_the_step_size(simulate: Simulator) -> None:
    """Keep the measured rate stable across the compared numerical step sizes."""
    coarse = simulate(duration=1000.0, dt=0.1)["mean_exc_rate"]
    fine = simulate(duration=1000.0, dt=0.05)["mean_exc_rate"]
    assert fine == pytest.approx(coarse, rel=0.1)


@BACKENDS
def test_mean_rate_counts_silent_time(simulate: Simulator) -> None:
    """Count the complete observation interval when reporting mean firing rate."""
    result = simulate()
    excitatory_spikes = sum(1 for neuron in result["spike_neurons"] if int(neuron) < 80)
    assert result["mean_exc_rate"] == pytest.approx(excitatory_spikes / 80 / 0.5, abs=0.051)


@BACKENDS
def test_stronger_inhibition_lowers_the_excitatory_rate(simulate: Simulator) -> None:
    # w_ei is inhibitory-to-excitatory in the model's post-pre convention.
    """Retain the lower excitatory rate under stronger inhibition."""
    weak = simulate(w_ei=0.1)["mean_exc_rate"]
    strong = simulate(w_ei=1.0)["mean_exc_rate"]
    assert strong < weak


@BACKENDS
def test_a_very_large_external_mean_terminates(simulate: Simulator) -> None:
    # 800 inputs x 50 Hz x 5 ms = 200 expected events per step.
    """Complete a finite network run under the declared large external drive."""
    assert simulate(ext_rate=50.0, duration=50.0, dt=5.0)["n_spikes"] > 0


def test_the_route_refuses_a_negative_external_rate() -> None:
    """Refuse a negative external-drive rate at the HTTP input boundary."""
    client = TestClient(
        create_app(), base_url="http://127.0.0.1", headers={"sec-fetch-site": "none"}
    )
    response = client.post("/api/network/ei", json={"ext_rate": -1.0})
    assert response.status_code == 422
