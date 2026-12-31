# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - Studio endpoints characterize

"""Focused suite: TestCharacterizeEndpoint from former test_studio_endpoints.py."""

from __future__ import annotations

import json
import math
from functools import partial
from pathlib import Path
from typing import Any

import pytest
from starlette.testclient import TestClient

from sc_neurocore.neurons.models.poisson import PoissonNeuron
from sc_neurocore.neurons.models.sc_stochastic_rate_adaptation import (
    SCStochasticRateAdaptationNeuron,
)
from sc_neurocore.studio.app import create_app
from sc_neurocore.studio.characterize import CHARACTERIZE_MAX_PARAMS, characterize_model
from sc_neurocore.studio.model_run_contract import ModelInputError, ModelSimulationFailure
from sc_neurocore.studio.model_simulate import simulate_model
from sc_neurocore.studio.platform import StudioRuntimeSettings
from sc_neurocore.studio.simulation import simulate
from tests.studio_endpoints_support import (
    MODEL,
)
from tests.studio_endpoints_support import client as client


def _stream(client: TestClient, request: dict[str, Any]) -> dict[str, Any]:
    """Run characterisation through the real progress worker."""
    with client.websocket_connect(
        "ws://127.0.0.1:8001/ws/progress", headers={"origin": "http://127.0.0.1:8001"}
    ) as socket:
        socket.send_json({"op": "characterize", "config": request})
        while (event := socket.receive_json())["type"] in ("progress", "heartbeat"):
            pass
    return dict(event)


def _results(client: TestClient, request: dict[str, Any]) -> dict[str, Any]:
    """Run both public transports and require identical scientific provenance."""
    response = client.post("/api/characterize", json=request)
    assert response.status_code == 200, response.text
    http: dict[str, Any] = response.json()
    event = _stream(client, request)
    assert event["type"] == "complete", event
    streamed = event["result"]
    for key in (
        "pattern",
        "base_run",
        "threshold",
        "fi_curve",
        "state_ranges",
        "sensitivity",
        "sensitivity_untried",
        "randomness",
        "contract",
        "analysis_metadata",
    ):
        assert http[key] == streamed[key], key
    return http


@pytest.mark.parametrize(
    ("seed", "steps", "spikes", "pattern", "description"),
    [
        (
            28,
            35,
            [0, 2, 9, 12, 14, 16, 20, 30],
            "adapting",
            "Spike-frequency adaptation (4.5→7.0 ms ISI)",
        ),
        (1, 50, [0, 3, 25, 30, 45, 47], "chaotic", "Highly irregular/chaotic (CV=0.831)"),
        (
            26,
            35,
            [0, 4, 7, 10, 15, 18, 21, 28, 30, 34],
            "irregular",
            "Irregular spiking (CV=0.370)",
        ),
    ],
    ids=["two-interval-ends", "one-interval-ends", "exactly-thirty-percent"],
)
def test_adaptation_uses_equal_windows_on_both_transports(
    client: TestClient, seed: int, steps: int, spikes: list[int], pattern: str, description: str
) -> None:
    """Replay known spike coordinates through simulation and both characterisation routes."""
    neuron = PoissonNeuron(dt_ms=1.0, rate_hz=150.0, seed=seed)
    assert [i for i in range(steps) if neuron.step()] == spikes
    request = {
        "name": "PoissonNeuron",
        "dt": 1.0,
        "duration": steps,
        "current": -1.0,
        "seed": seed,
        "params": {"rate_hz": 150.0},
    }
    response = client.post("/api/models/simulate", json=request)
    assert response.status_code == 200, response.text
    trace = response.json()
    assert trace["spikes"] == spikes
    result = _results(client, request)
    assert result["spike_count"] == len(spikes)
    assert result["pattern"] == trace["pattern"]
    assert result["pattern"]["pattern"] == pattern
    assert result["pattern"]["description"] == description


@pytest.mark.parametrize(
    ("dt", "intervals"),
    [(0.013, "0.0585→0.091"), (1e-8, "4.5e-08→7e-08"), (1e9, "4.5e+09→7e+09")],
    ids=["same-rounded-value", "below-display-precision", "large-intervals"],
)
def test_adaptation_description_preserves_measured_intervals(
    client: TestClient, dt: float, intervals: str
) -> None:
    """Show distinct physical times for the same seeded spikes on three clocks."""
    request = {
        "name": "PoissonNeuron",
        "dt": dt,
        "duration": 35 * dt,
        "current": -1.0,
        "seed": 28,
        "params": {"rate_hz": 150.0 / dt},
    }
    response = client.post("/api/models/simulate", json=request)
    assert response.status_code == 200, response.text
    trace = response.json()
    assert trace["spikes"] == [0, 2, 9, 12, 14, 16, 20, 30]
    result = _results(client, request)
    assert result["pattern"] == trace["pattern"]
    assert result["pattern"]["description"] == f"Spike-frequency adaptation ({intervals} ms ISI)"


class TestCharacterizeEndpoint:
    """The Studio characterisation endpoint."""

    def test_characterize_refuses_a_seed_for_a_deterministic_model(
        self, client: TestClient
    ) -> None:
        """Return the baseline's invalid trial metadata without running a sweep."""
        request = {"name": MODEL, "duration": 4.0, "seed": 123}
        response = client.post("/api/characterize", json=request)

        assert response.status_code == 422
        detail = response.json()["detail"]
        assert detail["error"] == "experiment_rejected"
        assert detail["field"] == "seed"
        assert detail["execution_mode"] == "refused"
        assert "fi_curve" not in response.json()

    def test_characterize_model(self, client: TestClient) -> None:
        """A model characterisation returns a pattern, an F-I curve and sensitivities."""
        r = client.post(
            "/api/characterize",
            json={
                "name": MODEL,
                "dt": 0.5,
                "duration": 20.0,
                "current": 10.0,
            },
        )
        assert r.status_code == 200
        data = r.json()
        assert "pattern" in data
        assert "fi_curve" in data
        assert "top_sensitivities" in data

    @pytest.mark.parametrize(
        ("current", "count", "zeros", "status", "lower", "upper", "spikes"),
        [(100, 2, 1, "partial", 0.0, 100.0, 16), (19, 20, 3, "bracketed", 6.0, 9.0, 4)],
    )
    def test_verified_fi_rates_and_onset_bracket(
        self,
        client: TestClient,
        current: int,
        count: int,
        zeros: int,
        status: str,
        lower: float,
        upper: float,
        spikes: int,
    ) -> None:
        """Separate integrally driven measurements from every refused fractional point."""
        request = {
            "name": "IntegerQIFNeuron",
            "current": current,
            "duration": 32,
            "dt": 1.0,
            "params": {"a": 1},
        }
        result = _results(client, request)
        assert result["randomness"]["kind"] == "none" and result["randomness"]["seed"] is None
        assert result["spike_count"] == spikes
        assert result["base_run"]["rate_hz"] == 1000.0 * spikes / 32
        assert result["threshold"]["status"] == status
        assert result["threshold"]["lower"] == lower
        assert result["threshold"]["upper"] == upper
        assert result["threshold_current"] == (upper if status == "bracketed" else None)
        curve = result["fi_curve"]
        assert curve["rates"].count(0.0) == zeros
        assert curve["rates"].count(None) == 20 - count
        assert result["contract"]["domain"] == ("complete" if count == 20 else "partial")
        for point, measured, verdict, reason in zip(
            curve["currents"], curve["rates"], curve["statuses"], curve["reasons"], strict=True
        ):
            single = client.post("/api/models/simulate", json={**request, "current": point})
            if single.status_code == 422:
                assert verdict == "refused" and measured is None
                assert "requires integral current samples" in reason
            else:
                assert single.status_code == 200, single.text
                assert verdict == "measured" and reason is None
                assert measured == pytest.approx(single.json()["stats"]["rate_hz"])
        row = result["sensitivity"][0]
        assert row["param"] == "a" and row["status"] == "measured"
        assert row["lower"]["value"] == 0 and row["upper"]["value"] == 2

    def test_invalid_constructor_perturbation_remains_visible(self, client: TestClient) -> None:
        """Report a refused neighbour beside an actual measurement at a legal integer."""
        result = _results(
            client,
            {
                "name": "IntegerQIFNeuron",
                "current": 19,
                "duration": 32,
                "dt": 1.0,
                "params": {"a": 1, "b": 0},
            },
        )
        for row in result["sensitivity"]:
            assert row["rate_change"] is None and row["status"] == "refused"
            assert row["lower"]["rate_hz"] is None and row["lower"]["status"] == "refused"
            assert row["upper"]["rate_hz"] is not None and row["upper"]["status"] == "measured"
        assert result["contract"]["domain"] == "partial"

    @pytest.mark.parametrize("extra", [0, 1, 7])
    def test_parameters_behind_the_limit_are_named(self, client: TestClient, extra: int) -> None:
        """A ranking of some parameters says which others of the request it never tried."""
        model = "BertramPhantomBurster"
        declared = client.get(f"/api/models/{model}").json()["params"]
        nonzero = {entry["name"]: entry["default"] for entry in declared if entry["default"]}
        params = dict(list(nonzero.items())[: CHARACTERIZE_MAX_PARAMS + extra])
        request = {"name": model, "current": 0.0, "duration": 1.0, "dt": 0.1, "params": params}

        result = _results(client, request)

        tried = [row["param"] for row in result["sensitivity"]]
        assert [*tried, *result["sensitivity_untried"]] == list(params)
        assert len(result["sensitivity_untried"]) == extra
        assert {row["status"] for row in result["sensitivity"]} == {"measured"}
        contract = result["contract"]
        assert contract["domain"] == ("partial" if extra else "complete")
        assert contract["domain_detail"]["sensitivity_untried"] == extra
        assert any("sensitivity_untried" in text for text in contract["limitations"])

    def test_zero_parameter_reports_why_relative_sensitivity_is_unavailable(
        self, client: TestClient
    ) -> None:
        """A real zero-valued coefficient has no scale for a relative perturbation."""
        result = _results(
            client, {"name": "AdExNeuron", "current": 10.0, "duration": 6.0, "params": {"a": 0.0}}
        )
        assert result["sensitivity"] == [
            {
                "param": "a",
                "status": "not_perturbable",
                "rate_change": None,
                "reason": "A relative perturbation has no scale at zero.",
            }
        ]
        assert result["top_sensitivities"] == []
        assert set(result["fi_curve"]["statuses"]) == {"measured"}
        assert result["contract"]["domain"] == "partial"

    def test_unrepresentable_sweep_is_refused_before_baseline_simulation(
        self, client: TestClient
    ) -> None:
        """Report the sweep limit before the baseline can enter an invalid numerical run."""
        request = {
            "name": "HodgkinHuxleyNeuron",
            "current": 1e308,
            "duration": 5.0,
            "dt": 0.01,
            "protocol": "ramp",
        }
        response = client.post("/api/characterize", json=request)
        assert response.status_code == 422, response.text
        assert response.json()["detail"] == {
            "error": "invalid_model_input",
            "model": "HodgkinHuxleyNeuron",
            "field": "current",
            "reason": "current is too large for a finite sweep",
        }
        with client.websocket_connect(
            "ws://127.0.0.1:8001/ws/progress", headers={"origin": "http://127.0.0.1:8001"}
        ) as socket:
            socket.send_json({"op": "characterize", "config": request})
            assert socket.receive_json() == {
                "type": "error",
                "msg": "Invalid simulation input",
                "detail": response.json()["detail"],
            }

    @pytest.mark.parametrize(
        ("changes", "field"),
        [
            ({"name": "WangBuzsakiNeuron", "dt": 0.5}, "dt"),
            ({"params": {"nope": 1.0}}, "params.nope"),
            ({"name": "NoSuchNeuron"}, "name"),
            ({"duration": 0.01}, "duration"),
        ],
    )
    def test_the_live_connection_names_the_reason_of_the_route(
        self, client: TestClient, changes: dict[str, Any], field: str
    ) -> None:
        """A refused characterisation ends its stream with the detail that the route answers."""
        request = {"name": "AdExNeuron", **changes}
        response = client.post("/api/characterize", json=request)
        assert response.status_code == 422, response.text
        detail = response.json()["detail"]
        assert detail["field"] == field and detail["reason"]
        assert _stream(client, request)["detail"] == detail

    @pytest.mark.parametrize(
        ("operation", "config", "detail"),
        [
            *(
                (
                    operation,
                    {},
                    {"error": "invalid_request", "field": "name", "reason": "Field required"},
                )
                for operation in ("characterize", "heatmap")
            ),
            (
                "characterize",
                {"name": "AdExNeuron", "duration": "long"},
                {
                    "error": "invalid_request",
                    "field": "duration",
                    "reason": "Input should be a valid number",
                },
            ),
            (
                "heatmap",
                {
                    "name": "AdExNeuron",
                    "param_x": "a",
                    "x_min": 1.0,
                    "x_max": 1.0,
                    "param_y": "b",
                    "y_min": 1.0,
                    "y_max": 2.0,
                },
                {
                    "error": "invalid_request",
                    "reason": (
                        "x axis bounds must differ: equal minimum and maximum would run every "
                        "point of the x axis on one parameter value"
                    ),
                },
            ),
        ],
    )
    def test_a_wrong_configuration_is_named_before_the_stream_starts(
        self, client: TestClient, operation: str, config: dict[str, Any], detail: dict[str, str]
    ) -> None:
        """The frame names the wrong field, or the rule that the whole request breaks."""
        with client.websocket_connect(
            "ws://127.0.0.1:8001/ws/progress", headers={"origin": "http://127.0.0.1:8001"}
        ) as socket:
            socket.send_json({"op": operation, "config": config})
            assert socket.receive_json() == {
                "type": "error",
                "msg": "Invalid request",
                "detail": detail,
            }

    def test_numerical_faults_in_actual_model_samples_do_not_become_silence(
        self, client: TestClient
    ) -> None:
        """Compare each sampled outcome with the actual model at the same drive."""
        request = {
            "name": "HodgkinHuxleyNeuron",
            "current": 8000.0,
            "duration": 5.0,
            "dt": 0.01,
            "protocol": "ramp",
        }
        result = _results(client, request)
        curve = result["fi_curve"]
        assert result["contract"]["domain"] == "partial"
        assert {"measured", "failed"} == set(curve["statuses"])
        failed_currents = []
        observed_rates = []
        for current, status, rate, reason in zip(
            curve["currents"], curve["statuses"], curve["rates"], curve["reasons"], strict=True
        ):
            response = client.post("/api/models/simulate", json={**request, "current": current})
            if status == "measured":
                assert response.status_code == 200, response.text
                assert rate == response.json()["stats"]["rate_hz"] and reason is None
                observed_rates.append(rate)
                continue
            assert response.status_code == 422, response.text
            detail = response.json()["detail"]
            assert detail["error"] == "model_simulation_failed"
            assert rate is None and reason == detail["diagnostic"]
            failed_currents.append(current)
        assert result["max_rate"] == max(observed_rates)
        assert _stream(client, {**request, "current": failed_currents[-1]}) == {
            "type": "error",
            "msg": "Simulation failed",
            "detail": detail,
        }

    @pytest.mark.parametrize(("protocol", "expected"), [("sine", 3), ("constant", 7)])
    def test_requested_drive_matches_the_ordinary_model_run(
        self,
        client: TestClient,
        protocol: str,
        expected: int,
    ) -> None:
        """Bind the drive actually simulated to both transport results."""
        request = {
            "name": "Izhikevich2007Neuron",
            "current": 500.0,
            "duration": 80.0,
            "dt": 0.1,
            "protocol": protocol,
            "frequency_hz": 10.0,
        }
        result = _results(client, request)
        single = client.post("/api/models/simulate", json=request)
        assert single.status_code == 200, single.text
        ordinary = single.json()
        assert result["spike_count"] == ordinary["spike_count"] == expected
        assert result["base_run"]["protocol"] == ordinary["experiment"]["protocol"]
        assert result["base_run"]["protocol"]["kind"] == protocol

    def test_sampled_rates_replay_the_explicit_seed(self, client: TestClient) -> None:
        """Compare the sweep's physical model samples with ordinary seeded requests."""
        request = {
            "name": "PoissonNeuron",
            "current": 350.0,
            "duration": 100.0,
            "dt": 1.0,
            "seed": 77,
            "trial": "replay",
        }
        result = _results(client, request)
        assert set(result["fi_curve"]["statuses"]) == {"measured"}
        for current, rate in zip(
            result["fi_curve"]["currents"], result["fi_curve"]["rates"], strict=True
        ):
            ordinary = client.post("/api/models/simulate", json={**request, "current": current})
            assert ordinary.status_code == 200, ordinary.text
            assert rate == ordinary.json()["stats"]["rate_hz"]
        assert result["max_rate"] > 0.0


STOCHASTIC_CHARACTERISATION = {
    "name": "SCStochasticRateAdaptationNeuron",
    "current": 35.0,
    "duration": 120.0,
    "dt": 1.0,
    "protocol": "sine",
    "frequency_hz": 17.0,
    "params": {"f_max": 260.0},
}


def _reference_characterisation_rate(seed: int, current: float, f_max: float) -> float:
    """Independently step the physical model over the complete sine drive."""
    model = SCStochasticRateAdaptationNeuron(seed=seed, f_max=f_max)
    count = sum(model.step(current * math.sin(math.tau * 17 * i / 1000)) for i in range(120))
    return 1000.0 * count / 120


def _assert_recorded_trial(result: dict[str, Any], seed: int) -> None:
    """Match baseline, all sampled rates and both parameter measurements."""
    assert result["base_run"]["protocol"]["kind"] == "sine"
    assert result["base_run"]["rate_hz"] == pytest.approx(
        _reference_characterisation_rate(seed, 35.0, 260.0)
    )
    curve = result["fi_curve"]
    assert curve["currents"] == pytest.approx([105.0 * p / 19 for p in range(20)])
    assert curve["rates"] == pytest.approx(
        [_reference_characterisation_rate(seed, current, 260.0) for current in curve["currents"]]
    )
    assert curve["statuses"] == ["measured"] * 20
    [row] = result["sensitivity"]
    assert row["param"] == "f_max" and row["status"] == "measured"
    assert row["lower"]["value"] == 234.0 and row["upper"]["value"] == 286.0
    low = _reference_characterisation_rate(seed, 35.0, 234.0)
    high = _reference_characterisation_rate(seed, 35.0, 286.0)
    assert row["lower"]["rate_hz"] == pytest.approx(low)
    assert row["upper"]["rate_hz"] == pytest.approx(high)
    assert row["rate_change"] == pytest.approx(abs(high - low))


def test_characterisation_reuses_a_wide_constructor_seed_for_real_param_changes(
    client: TestClient,
) -> None:
    """Keep the exact recorded seed separate from measured parameter effects."""
    seed = 2**53 + 1
    result = _results(
        client,
        {**STOCHASTIC_CHARACTERISATION, "params": {"seed": seed, "f_max": 260.0}},
    )
    _assert_recorded_trial(result, seed)
    assert result["randomness"]["seed"] == seed
    assert result["randomness"]["seed_source"] == "request"
    curve = result["fi_curve"]
    assert curve["rates"] != pytest.approx(
        [_reference_characterisation_rate(seed - 1, value, 260.0) for value in curve["currents"]]
    )


@pytest.mark.parametrize("transport", ["http", "stream"])
def test_characterisation_replays_the_single_seed_from_a_fresh_trial(
    client: TestClient,
    transport: str,
) -> None:
    """The entire measured bundle can be replayed using the worker's seed."""
    body = {**STOCHASTIC_CHARACTERISATION, "trial": "fresh"}
    if transport == "http":
        response = client.post("/api/characterize", json=body)
        assert response.status_code == 200, response.text
        fresh = response.json()
    else:
        event = _stream(client, body)
        assert event["type"] == "complete", event
        fresh = event["result"]
    randomness = fresh["randomness"]
    seed = randomness["seed"]
    assert isinstance(seed, int) and 0 <= seed < 2**63
    assert randomness["seed_source"] == "drawn" and randomness["effective_trial"] == "fresh"
    _assert_recorded_trial(fresh, seed)
    replayed = _results(client, {**STOCHASTIC_CHARACTERISATION, "seed": seed, "trial": "replay"})
    for key in ("pattern", "base_run", "fi_curve", "state_ranges", "sensitivity", "threshold"):
        assert replayed[key] == fresh[key], key
    assert replayed["randomness"]["seed_source"] == "request"


@pytest.mark.parametrize(
    ("dt", "duration"), [(1e155, 1e156), (1e-165, 1e-164)], ids=["large-clock", "small-clock"]
)
def test_characterisation_preserves_scale_free_classification(
    client: TestClient, dt: float, duration: float
) -> None:
    """Report the observed variability through HTTP and streamed analysis."""
    request = {
        "name": "GatedLIFNeuron",
        "current": 1.5,
        "protocol": "ramp",
        "params": {"gate_v": 1.0},
        "dt": dt,
        "duration": duration,
    }
    result = _results(client, request)
    assert result["pattern"]["pattern"] == "irregular"
    assert result["pattern"]["isi_cv"] == 0.333


@pytest.mark.parametrize(
    ("voltage", "threshold", "parameter", "available_side", "unavailable_side"),
    [
        (1e308, 1.7e308, "v_threshold", "lower", "upper"),
        (-1.7e308, 1.5e308, "v", "upper", "lower"),
    ],
    ids=["positive-overflow", "negative-overflow"],
)
def test_characterisation_keeps_finite_ranges_and_representable_perturbations(
    client: TestClient,
    voltage: float,
    threshold: float,
    parameter: str,
    available_side: str,
    unavailable_side: str,
) -> None:
    """Keep exact finite voltages and the measured side of a bounded domain."""
    request = {
        "name": "GatedLIFNeuron",
        "current": 0.0,
        "duration": 4.0,
        "params": {"v": voltage, "gate_v": 1.0, "gate_i": 0.0, "v_threshold": threshold},
    }
    simulation = client.post("/api/models/simulate", json=request)
    assert simulation.status_code == 200, simulation.text
    assert simulation.json()["raw"]["states"]["v"] == [voltage] * 4

    result = _results(client, request)
    expected_range = {"min": voltage, "max": voltage, "mean": voltage}
    assert result["state_ranges"]["v"] == expected_range
    [refused] = [row for row in result["sensitivity"] if row["param"] == parameter]
    assert refused["status"] == "refused"
    assert refused["rate_change"] is None
    assert "finite floating-point range" in refused["reason"]
    assert unavailable_side not in refused
    observed = refused[available_side]
    assert observed["status"] == "measured"
    assert observed["rate_hz"] == 0.0
    assert math.isfinite(observed["value"])


def test_numerical_failures_do_not_turn_a_silent_baseline_into_a_complete_sweep() -> None:
    """A real overflow at every sampled drive leaves onset and maximum rate unknown."""
    # At the baseline v stays at zero. A nonnegative drive or a change to b
    # starts a quadratic trajectory that diverges within the next 32 steps.
    request: dict[str, Any] = {
        "equations": ["dv/dt = v * v + (I + 3) * (I + 3) + (b - 2) * (b - 2) + a"],
        "current": -3.0,
        "params": {"a": 0.0, "b": 2.0},
        "init": {"v": 0.0},
        "dt": 1.0,
        "duration": 32.0,
    }
    assert simulate(**request)["states"]["v"] == [0.0] * 32
    with pytest.raises(ModelSimulationFailure) as failed:
        simulate(**{**request, "current": 0.0})
    assert failed.value.step == 9
    assert "non-finite" in failed.value.diagnostic
    result = characterize_model(simulate, request)
    assert result["base_run"]["rate_hz"] == 0.0
    assert len(result["fi_curve"]["currents"]) == 20
    assert set(result["fi_curve"]["statuses"]) == {"failed"}
    assert set(result["fi_curve"]["rates"]) == {None}
    assert set(result["fi_curve"]["reasons"]) == {failed.value.diagnostic}
    assert result["threshold"]["status"] == "unknown"
    assert result["max_rate"] is None
    assert result["contract"]["domain"] == "empty"
    assert [row["status"] for row in result["sensitivity"]] == ["not_perturbable", "failed"]


@pytest.mark.parametrize(
    ("rate", "status", "upper"), [(0.0, "no_firing_observed", None), (500.0, "partial", 0.0)]
)
def test_sampled_onset_without_a_silent_bracket(
    rate: float, status: str, upper: float | None
) -> None:
    """Distinguish measured silence from firing without a lower bound."""
    result = characterize_model(
        simulate,
        {
            "equations": ["dv/dt = 1"],
            "threshold": "v > 2" if rate == 0.0 else "v > 1",
            "reset": "v = 0",
            "init": {"v": 0.0},
            "current": 10.0,
            "dt": 1.0,
            "duration": 2.0,
        },
    )
    assert set(result["fi_curve"]["rates"]) == {rate}
    assert result["threshold"]["status"] == status
    assert result["threshold"]["upper"] == upper
    assert result["threshold"]["lower"] is None
    assert result["threshold_current"] is None
    assert result["max_rate"] == rate


def test_characterisation_refuses_an_unrepresentable_rate_from_a_legacy_run() -> None:
    """Protect the public Python analysis boundary from an older real producer."""
    fixture = Path(__file__).parent / "fixtures" / "studio_characterize_legacy_rate.json"
    retained = json.loads(fixture.read_text(encoding="utf-8"))
    request = retained["request"]
    result: dict[str, Any] = retained["result"]
    assert result["dt"] == request["dt"] and result["spike_count"] == 1
    assert result["stats"]["rate_hz"] == "Infinity"
    result["stats"]["rate_hz"] = float(result["stats"]["rate_hz"])

    def recorded_run(**config: Any) -> dict[str, Any]:
        """Read the recorded baseline from its original simulation configuration."""
        assert config == request
        return result

    with pytest.raises(RuntimeError, match="Simulator returned an invalid firing rate"):
        characterize_model(recorded_run, request)
    with pytest.raises(ModelInputError, match="too short for a finite firing rate") as refused:
        simulate_model(**request)
    assert refused.value.field == "duration"


@pytest.mark.parametrize("rate", [-1.0, float("nan")])
def test_malformed_simulator_rates_fail_the_analysis(rate: float, tmp_path: Path) -> None:
    """Reject a damaged baseline loaded from disk before running the sweep."""
    measured = simulate(
        ["dv/dt = I"], threshold="v > 0", reset="v = 0", current=1.0, dt=1.0, duration=2.0
    )
    assert measured["stats"]["rate_hz"] == 1000.0
    # Legacy recordings store non-finite values as strings to keep the JSON valid.
    measured["stats"]["rate_hz"] = "NaN" if math.isnan(rate) else rate
    record = tmp_path / "baseline.json"
    record.write_text(json.dumps(measured, allow_nan=False), encoding="utf-8")
    with (
        record.open(encoding="utf-8") as stream,
        pytest.raises(RuntimeError, match="invalid firing rate"),
    ):
        characterize_model(simulate, {}, simulate_baseline=partial(json.load, stream))


def test_sweep_rejects_an_overflowing_domain_before_sampling() -> None:
    """Refuse finite input whose requested sweep limit would overflow."""
    with pytest.raises(ModelInputError, match="too large for a finite sweep"):
        characterize_model(simulate, {"equations": ["dv/dt = 0"], "current": 1e308})


def test_a_single_slow_spike_brackets_onset_on_both_transports(client: TestClient) -> None:
    """One recorded event in a thousand seconds must count as firing."""
    request = {
        "name": "PoissonNeuron",
        "dt": 1_000_000.0,
        "duration": 1_000_000.0,
        "seed": 1,
        "current": 5.0,
        "params": {"rate_hz": 1.0},
    }
    result = _results(client, request)
    assert result["spike_count"] == 1
    assert result["base_run"]["rate_hz"] == result["pattern"]["rate_hz"] == 0.001
    curve = result["fi_curve"]
    assert curve["rates"] == [0.0] + [0.001] * 19
    assert result["threshold"]["status"] == "bracketed"
    assert result["threshold"]["lower"] == 0
    assert result["threshold"]["upper"] == curve["currents"][1]
    assert result["max_rate"] == 0.001


@pytest.mark.parametrize("legacy", [True, False], ids=["constructor", "trial"])
def test_characterisation_budget_charges_only_measured_parameters(
    tmp_path: Path, legacy: bool
) -> None:
    """One baseline, twenty current levels and two runs for the varying parameter."""
    seed = 2**53 + 1
    body: dict[str, Any] = dict(STOCHASTIC_CHARACTERISATION)
    if legacy:
        body["params"] = {"seed": seed, "f_max": 260.0}
    else:
        body["seed"] = seed
    for limit in (22, 23):
        settings = StudioRuntimeSettings(
            job_root_path=str(tmp_path / str(limit)), max_sync_analysis_simulations=limit
        )
        with TestClient(
            create_app(settings),
            base_url="http://127.0.0.1:8001",
            headers={"origin": "http://127.0.0.1:8001"},
        ) as studio:
            if limit == 23:
                result = _results(studio, body)
                _assert_recorded_trial(result, seed)
                assert result["randomness"]["seed"] == seed
            else:
                direct = studio.post("/api/characterize", json=body)
                assert direct.status_code == 422, direct.text
                detail = direct.json()["detail"]
                assert (detail["limit"], detail["projected"], detail["allowed"]) == (
                    "simulations",
                    23,
                    22,
                )
                frame = _stream(studio, body)
                assert frame["type"] == "error"
                assert frame["code"] == "analysis_budget_exceeded"
