# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - Studio endpoints characterize

"""Focused suite: TestCharacterizeEndpoint from former test_studio_endpoints.py."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

if TYPE_CHECKING:
    from starlette.testclient import TestClient

from sc_neurocore.studio.characterize import characterize_model
from sc_neurocore.studio.model_run_contract import ModelInputError, ModelSimulationFailure
from tests.studio_endpoints_support import (
    MODEL,
)
from tests.studio_endpoints_support import client as client


def _results(client: TestClient, request: dict[str, Any]) -> dict[str, Any]:
    """Run both public transports and require identical scientific provenance."""
    response = client.post("/api/characterize", json=request)
    assert response.status_code == 200, response.text
    http: dict[str, Any] = response.json()
    with client.websocket_connect(
        "ws://127.0.0.1:8001/ws/progress", headers={"origin": "http://127.0.0.1:8001"}
    ) as socket:
        socket.send_json({"op": "characterize", "config": request})
        while (event := socket.receive_json())["type"] == "progress":
            pass
    assert event["type"] == "complete", event
    streamed = event["result"]
    for key in (
        "base_run",
        "threshold",
        "fi_curve",
        "sensitivity",
        "contract",
        "analysis_metadata",
    ):
        assert http[key] == streamed[key], key
    return http


class TestCharacterizeEndpoint:
    """The Studio characterisation endpoint."""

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


def _trace_at_rate(rate: float) -> dict[str, Any]:
    """Provide a small simulator trace for fault and threshold boundary controls."""
    spikes = [0] if rate > 0 else []
    return {
        "time": [0.0, 1.0],
        "states": {"v": [-65.0, -64.0]},
        "spikes": spikes,
        "spike_count": len(spikes),
        "stats": {"rate_hz": rate},
        "n_steps": 2,
        "dt": 1.0,
    }


def test_numerical_failures_do_not_turn_a_silent_baseline_into_a_complete_sweep() -> None:
    """A declared numerical failure leaves the highest rate and onset unknown."""

    def unstable_after_baseline(**config: Any) -> dict[str, Any]:
        """Give one valid baseline, then refuse every independent sample."""
        if config["current"] == -3.0 and config["params"]["b"] == 2.0:
            return _trace_at_rate(0.0)
        raise ModelSimulationFailure(
            model="IntegerQIFNeuron",
            backend="python",
            step=1,
            time_ms=1.0,
            diagnostic="Non-finite state v",
        )

    result = characterize_model(
        unstable_after_baseline, {"current": -3.0, "params": {"a": 0.0, "b": 2.0}}
    )
    assert result["base_run"]["rate_hz"] == 0.0
    assert set(result["fi_curve"]["statuses"]) == {"failed"}
    assert set(result["fi_curve"]["rates"]) == {None}
    assert set(result["fi_curve"]["reasons"]) == {"Non-finite state v"}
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
    result = characterize_model(lambda **_: _trace_at_rate(rate), {"current": 10.0})
    assert result["threshold"]["status"] == status
    assert result["threshold"]["upper"] == upper
    assert result["threshold"]["lower"] is None
    assert result["threshold_current"] is None
    assert result["max_rate"] == rate


@pytest.mark.parametrize("rate", [-1.0, float("nan")])
def test_malformed_simulator_rates_fail_the_analysis(rate: float) -> None:
    """A bad numerical payload is a terminal fault rather than a result."""
    with pytest.raises(RuntimeError, match="invalid firing rate"):
        characterize_model(lambda **_: _trace_at_rate(rate), {"current": 10.0})


def test_sweep_rejects_an_overflowing_domain_before_sampling() -> None:
    """Refuse finite input whose requested sweep limit would overflow."""
    with pytest.raises(ModelInputError, match="too large for a finite sweep"):
        characterize_model(lambda **_: _trace_at_rate(0.0), {"current": 1e308})
