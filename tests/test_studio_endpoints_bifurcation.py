# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - Studio endpoints bifurcation

"""Real seeded extrema sweeps across the public Studio transports."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Iterator
from pathlib import Path
from statistics import fmean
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
    """Run the actual Studio application and process ledger in isolated storage."""
    settings = StudioRuntimeSettings(job_root_path=str(tmp_path / "jobs"))
    with TestClient(
        create_app(settings),
        base_url="http://127.0.0.1:8001",
        headers={"Origin": "http://127.0.0.1:5173"},
    ) as studio:
        yield studio


class TestBifurcationEndpoint:
    """The Studio bifurcation endpoint."""

    def test_bifurcation_model(self, client: TestClient) -> None:
        """A model bifurcation returns parameter values and attractors."""
        r = client.post(
            "/api/bifurcation",
            json={
                "model_name": MODEL,
                "duration": 20.0,
                "current": 10.0,
                "params": {"v_rest": -65.0},
                "sweep_param": "v_rest",
                "sweep_min": -75,
                "sweep_max": -55,
                "sweep_steps": 5,
            },
        )
        assert r.status_code == 200
        data = r.json()
        assert "param_values" in data
        assert "attractors" in data


@pytest.mark.parametrize(
    ("model", "parameter"),
    [("McCullochPittsNeuron", "theta"), ("AmariNeuralField", "n")],
    ids=["no state", "a field of states"],
)
@pytest.mark.parametrize("variable", [None, "u"])
def test_a_model_without_a_scalar_state_is_refused_in_words(
    client: TestClient, model: str, parameter: str, variable: str | None
) -> None:
    """A sweep that has nothing to analyse is the caller's choice, not a fault of the service."""
    refused = client.post(
        "/api/bifurcation",
        json={
            "model_name": model,
            "duration": 20.0,
            "sweep_param": parameter,
            "sweep_min": 4,
            "sweep_max": 8,
            "sweep_steps": 5,
            "variable": variable,
        },
    )
    assert (refused.status_code, refused.json()) == (
        422,
        {
            "detail": {
                "error": "invalid_model_input",
                "model": model,
                "field": "variable",
                "reason": "this model records no scalar state, so there is no trace to analyse",
            }
        },
    )


@pytest.mark.parametrize(
    ("source", "model", "recorded"),
    [
        ({"equations": ["dv/dt = a - v", "dw/dt = -w"], "params": {"a": 1.0}}, "ode", "v, w"),
        (
            {"model_name": "QuantumInspiredLIFNeuron"},
            "QuantumInspiredLIFNeuron",
            "theta, z_re, z_im",
        ),
    ],
    ids=["equations", "model"],
)
def test_an_unknown_variable_is_answered_with_the_recorded_ones(
    client: TestClient, source: dict[str, object], model: str, recorded: str
) -> None:
    """The caller reads which names the run has."""
    refused = client.post(
        "/api/bifurcation",
        json={
            **source,
            "duration": 20.0,
            "sweep_param": "a" if model == "ode" else "theta",
            "sweep_min": 0.4,
            "sweep_max": 0.8,
            "sweep_steps": 5,
            "variable": "x",
        },
    )
    assert refused.status_code == 422, refused.text
    assert refused.json()["detail"] == {
        "error": "invalid_model_input",
        "model": model,
        "field": "variable",
        "reason": f"'x' is not a state trace of this run, which records {recorded}",
    }


def _late_extrema(trace: list[float]) -> tuple[list[float], str]:
    """Find strict turns in a short full-resolution trace with no plateaus."""
    tail = trace[len(trace) // 2 :]
    assert 10 <= len(tail) <= 40
    assert all(a != b for a, b in zip(tail, tail[1:], strict=False))
    turns = {
        round(b, 2)
        for a, b, c in zip(tail, tail[1:], tail[2:], strict=False)
        if (a < b and c < b) or (a > b and c > b)
    }
    return (sorted(turns), "extrema") if turns else ([round(fmean(tail), 2)], "fixed_point")


def _reference_quantum_trace(seed: int, theta: float) -> list[float]:
    """Step the real seeded model independently under the signed sine drive."""
    from sc_neurocore.neurons.models.quantum_inspired_lif import QuantumInspiredLIFNeuron

    model = QuantumInspiredLIFNeuron(seed=seed, theta=theta, dt=1.0)
    trace = []
    for i in range(64):
        model.step(1.25 * math.sin(math.tau * 17 * i / 1000))
        trace.append(model.z_re)
    return trace


MODEL_SWEEP = {
    "model_name": "QuantumInspiredLIFNeuron",
    "protocol": "sine",
    "frequency_hz": 17.0,
    "current": 1.25,
    "dt": 1.0,
    "duration": 64.0,
    "sweep_param": "theta",
    "sweep_min": 0.4,
    "sweep_max": 0.8,
    "sweep_steps": 5,
    "variable": "z_re",
}


@pytest.mark.parametrize("legacy", [False, True], ids=["experiment-seed", "constructor-seed"])
def test_model_bifurcation_preserves_the_exact_seed(client: TestClient, legacy: bool) -> None:
    """Compare each measured cell with independent stochastic model steps."""
    seed = 2**53 + 1
    body = {**MODEL_SWEEP, **({"params": {"seed": seed}} if legacy else {"seed": seed})}
    response = client.post("/api/bifurcation", json=body)
    assert response.status_code == 200, response.text
    measurement = response.json()
    assert measurement["param_values"] == pytest.approx([0.4, 0.5, 0.6, 0.7, 0.8])
    assert measurement["frequency_hz"] == 17
    expected = [
        _late_extrema(_reference_quantum_trace(seed, theta))
        for theta in measurement["param_values"]
    ]
    assert (
        list(zip(measurement["attractors"], measurement["attractor_kinds"], strict=True))
        == expected
    )
    assert expected[2] != _late_extrema(_reference_quantum_trace(seed - 1, 0.6))
    assert measurement["randomness"]["seed"] == seed
    assert measurement["randomness"]["seed_source"] == "request"
    assert "randomness" in measurement["analysis_metadata"]["output_keys"]


def test_fresh_equation_bifurcation_replays_through_direct_and_hosted_routes(
    client: TestClient,
) -> None:
    """Reproduce from a worker seed without conflating it with an equation coefficient."""
    inputs = {
        "equations": ["dv/dt = -v + I + seed + xi"],
        "params": {"seed": 0.5},
        "protocol": "sine",
        "frequency_hz": 17,
        "current": 0.8,
        "duration": 12.8,
        "dt": 0.2,
    }
    sweep: dict[str, Any] = {
        **inputs,
        "sweep_param": "seed",
        "sweep_min": 0.3,
        "sweep_max": 0.7,
        "sweep_steps": 5,
    }
    request = client.post(
        "/api/analysis/jobs",
        json={"analysis": "bifurcation", "payload": {**sweep, "trial": "fresh"}},
    )
    assert request.status_code == 200, request.text
    job = _poll_job_completed(client, request.json()["status_route"], timeout_s=time_limit(300))
    assert job["execution_model"] == "process"
    fresh = job["result"]
    assert fresh["randomness"]["seed_source"] == "drawn"
    seed = fresh["randomness"]["seed"]
    assert 0 <= seed < 2**63
    request_body = {**sweep, "seed": seed, "trial": "replay"}
    direct = client.post("/api/bifurcation", json=request_body)
    assert direct.status_code == 200, direct.text
    replay = direct.json()
    assert replay["randomness"]["seed"] == seed
    assert replay["attractors"] == fresh["attractors"]
    assert replay["attractor_kinds"] == fresh["attractor_kinds"]
    for axis, extrema in zip(replay["param_values"], replay["attractors"], strict=True):
        reference = client.post(
            "/api/simulate", json={**inputs, "params": {"seed": axis}, "seed": seed}
        )
        assert reference.status_code == 200, reference.text
        actual, _ = _late_extrema(reference.json()["raw"]["states"]["v"])
        assert extrema == actual

    submission = client.post(
        "/api/studio/host-jobs", json={"operation": "bifurcation", "request": request_body}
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
    for field in ("attractors", "attractor_kinds", "randomness", "analysis_metadata"):
        assert hosted["result"][field] == replay[field]


def test_bifurcation_honours_a_model_seed_axis_without_a_competing_trial(
    client: TestClient,
) -> None:
    """Keep the distinct RNG coordinate on each point and refuse ambiguous input."""
    body = {
        **MODEL_SWEEP,
        "params": {"theta": 0.6},
        "sweep_param": "seed",
        "sweep_min": 71,
        "sweep_max": 75,
    }
    direct = client.post("/api/bifurcation", json=body)
    assert direct.status_code == 200, direct.text
    result = direct.json()
    assert result["param_values"] == [71, 72, 73, 74, 75]
    assert result["attractors"] == [
        _late_extrema(_reference_quantum_trace(seed, 0.6))[0] for seed in range(71, 76)
    ]
    assert result["randomness"]["seed_source"] == "sweep-axis"
    assert result["randomness"]["seed"] is None

    for conflicting in (
        {"seed": 73},
        {"trial": "fresh"},
        {"sweep_min": 2**53, "sweep_max": 2**53 + 4},
    ):
        refused = client.post("/api/bifurcation", json={**body, **conflicting})
        assert refused.status_code == 422, refused.text
        assert refused.json()["detail"]["field"] == "seed"


def test_bifurcation_refuses_seed_without_a_stochastic_experiment(client: TestClient) -> None:
    """Reject a seed on equations whose state cannot depend on one."""
    response = client.post(
        "/api/bifurcation",
        json={
            "equations": ["dv/dt = -v + I + offset"],
            "seed": 73,
            "sweep_param": "offset",
            "sweep_min": 0,
            "sweep_max": 1,
            "sweep_steps": 5,
        },
    )
    assert response.status_code == 422, response.text
    assert response.json()["detail"]["field"] == "seed"


def test_bifurcation_distinguishes_a_steady_trace_from_too_few_samples(
    client: TestClient,
) -> None:
    """Expose data sufficiency through the real solver and selected trace."""
    body = {
        "equations": ["dv/dt = scale * I"],
        "current": 0.0,
        "dt": 1.0,
        "init": {"v": 0.375},
        "sweep_param": "scale",
        "sweep_min": 0.5,
        "sweep_max": 1.5,
        "sweep_steps": 5,
    }
    steady = client.post("/api/bifurcation", json={**body, "duration": 32.0})
    assert steady.status_code == 200, steady.text
    assert steady.json()["variable"] == "v"
    assert steady.json()["attractor_kinds"] == ["fixed_point"] * 5
    assert steady.json()["attractors"] == [[0.38]] * 5

    short = client.post("/api/bifurcation", json={**body, "duration": 8.0})
    assert short.status_code == 200, short.text
    assert short.json()["attractor_kinds"] == ["insufficient_samples"] * 5
    assert short.json()["attractors"] == [[] for _ in range(5)]


def test_bifurcation_refuses_a_state_missing_from_the_solved_model(client: TestClient) -> None:
    """Report an invalid trace selector with no successful measurement."""
    body = {
        "equations": ["dv/dt = -v + I * gain"],
        "sweep_param": "gain",
        "sweep_min": 0.5,
        "sweep_max": 1.5,
        "sweep_steps": 5,
    }
    measured = client.post("/api/bifurcation", json={**body, "variable": "v"})
    assert measured.status_code == 200, measured.text
    assert len(measured.json()["attractors"]) == 5

    response = client.post("/api/bifurcation", json={**body, "variable": "w"})
    assert response.status_code == 422, response.text
    assert set(response.json()) == {"detail"}
