# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - Studio endpoints sensitivity

"""Sensitivity under a shared trial across the public Studio transports."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from starlette.testclient import TestClient

from sc_neurocore.studio.app import create_app
from sc_neurocore.studio.platform import StudioRuntimeSettings
from tests.studio_endpoints_support import MODEL
from tests.test_studio_analysis_jobs import _poll_job_completed
from tools.host_limits import time_limit


@pytest.fixture
def client(tmp_path: Path) -> Iterator[TestClient]:
    """Own the actual local Studio service, workers and their job ledger."""
    settings = StudioRuntimeSettings(job_root_path=str(tmp_path / "jobs"))
    with TestClient(
        create_app(settings),
        base_url="http://127.0.0.1:8001",
        headers={"Origin": "http://127.0.0.1:5173"},
    ) as studio:
        yield studio


class TestSensitivityEndpoint:
    """The Studio sensitivity endpoint."""

    def test_sensitivity_model(self, client: TestClient) -> None:
        """A model sensitivity sweep returns the base rate and sensitivities."""
        r = client.post(
            "/api/sensitivity",
            json={
                "model_name": MODEL,
                "duration": 20.0,
                "current": 10.0,
            },
        )
        assert r.status_code == 200
        data = r.json()
        assert "base_rate" in data
        assert "sensitivities" in data


@pytest.mark.parametrize("legacy", [False, True], ids=["experiment-seed", "constructor-seed"])
def test_catalogue_sensitivity_holds_seed_and_drive_fixed(client: TestClient, legacy: bool) -> None:
    """Compare baseline and perturbations to independent steps of the seeded model."""
    from sc_neurocore.neurons.models.sc_stochastic_rate_adaptation import (
        SCStochasticRateAdaptationNeuron,
    )

    seed = 2**53 + 1
    current, frequency = 75.0, 17.0
    duration = 400
    body = {
        "model_name": "SCStochasticRateAdaptationNeuron",
        "dt": 1,
        "duration": duration,
        "current": current,
        "protocol": "sine",
        "frequency_hz": frequency,
        "params": {"f_max": 240, "delta_a": 0, **({"seed": seed} if legacy else {})},
        **({} if legacy else {"seed": seed}),
    }
    response = client.post("/api/sensitivity", json=body)
    assert response.status_code == 200, response.text
    result = response.json()
    expected: list[float] = []
    for maximum in (240, 216, 264):
        model = SCStochasticRateAdaptationNeuron(seed=seed, f_max=maximum, delta_a=0)
        spikes = sum(
            model.step(current * math.sin(math.tau * frequency * i / 1000)) for i in range(duration)
        )
        expected.append(spikes * 1000 / duration)
    base, minus, plus = expected
    assert base > 0 and minus != plus
    rows = {row["param"]: row for row in result["sensitivities"]}
    assert set(rows) == {"f_max", "delta_a"}
    assert result["base_rate"] == base
    assert rows["f_max"]["rate_minus"] == minus
    assert rows["f_max"]["rate_plus"] == plus
    assert rows["f_max"]["sensitivity"] == round(abs(plus - minus) / (0.2 * base), 4)
    assert rows["delta_a"]["sensitivity"] is None
    assert result["randomness"]["seed"] == seed
    assert result["randomness"]["seed_source"] == "request"

    if legacy:
        submission = client.post(
            "/api/analysis/jobs", json={"analysis": "sensitivity", "payload": body}
        )
        assert submission.status_code == 200, submission.text
        receipt = submission.json()
        assert receipt["projected_simulations"] == 5
        record = _poll_job_completed(client, receipt["status_route"], timeout_s=time_limit(300))
        assert record["execution_model"] == "process"
        for field in ("base_rate", "sensitivities", "randomness", "analysis_metadata"):
            assert record["result"][field] == result[field]


def test_fresh_equation_sensitivity_replays_through_direct_process_and_hosted_routes(
    client: TestClient,
) -> None:
    """Reproduce the worker's seeded results through the API and sealed host artifact."""
    coefficient = 0.5
    body: dict[str, Any] = {
        "equations": ["dv/dt = -v + I + seed + xi"],
        "threshold": "v > 0.8",
        "reset": "v = 0",
        "params": {"seed": coefficient},
        "duration": 100.0,
        "dt": 0.1,
        "current": 0.8,
        "protocol": "sine",
        "frequency_hz": 17,
    }
    request = client.post(
        "/api/analysis/jobs",
        json={"analysis": "sensitivity", "payload": {**body, "trial": "fresh"}},
    )
    assert request.status_code == 200, request.text
    assert request.json()["projected_simulations"] == 3
    job = _poll_job_completed(client, request.json()["status_route"], timeout_s=time_limit(300))
    assert job["execution_model"] == "process"
    fresh = job["result"]
    assert fresh["randomness"]["seed_source"] == "drawn"
    assert fresh["randomness"]["effective_trial"] == "fresh"
    seed = fresh["randomness"]["seed"]
    assert 0 <= seed < 2**63
    replay = {**body, "seed": seed, "trial": "replay"}
    direct = client.post("/api/sensitivity", json=replay)
    assert direct.status_code == 200, direct.text
    result = direct.json()
    assert result["randomness"]["seed"] == seed
    assert result["base_rate"] == fresh["base_rate"]
    assert result["sensitivities"] == fresh["sensitivities"]
    assert "randomness" in result["analysis_metadata"]["output_keys"]

    rates = []
    for value in (coefficient, coefficient - coefficient * 0.1, coefficient + coefficient * 0.1):
        ordinary = client.post("/api/simulate", json={**replay, "params": {"seed": value}})
        assert ordinary.status_code == 200, ordinary.text
        rates.append(len(ordinary.json()["spikes"]) * 10)
    row = result["sensitivities"][0]
    assert row["param"] == "seed"
    assert [result["base_rate"], row["rate_minus"], row["rate_plus"]] == rates

    submission = client.post(
        "/api/studio/host-jobs", json={"operation": "sensitivity", "request": replay}
    )
    assert submission.status_code == 200, submission.text
    status = f"/api/studio/jobs/{submission.json()['job_id']}"
    hosted = _poll_job_completed(client, status, timeout_s=time_limit(300))
    assert hosted["execution_model"] == "process"
    artifact = client.get(f"{status}/artifacts/host/result.json")
    assert artifact.status_code == 200, artifact.text
    assert artifact.json() == hosted["result"]
    assert any(
        entry["sha256"] == hashlib.sha256(artifact.content).hexdigest()
        for entry in hosted["artifacts"]
        if entry["relative_path"] == "host/result.json"
    )
    for field in ("base_rate", "sensitivities", "randomness", "analysis_metadata"):
        assert hosted["result"][field] == result[field]


def test_sensitivity_refuses_seed_for_deterministic_equations(client: TestClient) -> None:
    """Reject a seed that cannot control the requested reference or perturbations."""
    response = client.post("/api/sensitivity", json={"equations": ["dv/dt = I"], "seed": 73})
    assert response.status_code == 422, response.text
    assert response.json()["detail"]["field"] == "seed"
