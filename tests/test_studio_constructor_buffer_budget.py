# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio catalogue buffer admission over public routes

"""Check constructor limits without substituting any model or job service."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from starlette.testclient import TestClient

from sc_neurocore.studio.app import create_app
from sc_neurocore.studio.platform import StudioRuntimeSettings

ELEMENT_LIMIT = 2_000_000
HYBRID = "HybridLinearAttentionNeuron"


@pytest.fixture
def client(tmp_path: Path) -> Iterator[TestClient]:
    """Start Studio with its actual local jobs and an isolated workspace."""
    settings = StudioRuntimeSettings(job_root_path=str(tmp_path / "jobs"))
    with TestClient(
        create_app(settings),
        base_url="http://127.0.0.1",
        headers={"sec-fetch-site": "none"},
    ) as studio:
        yield studio


@pytest.mark.parametrize(
    ("name", "parameters"),
    [
        ("AmariNeuralField", {"n": 1414}),
        ("ContinuousAttractorNeuron", {"n_units": 1414}),
        (HYBRID, {"dim": 10, "window_size": ELEMENT_LIMIT - 9}),
        ("LeakyCompeteFireNeuron", {"n_units": ELEMENT_LIMIT + 1}),
        ("RallCableNeuron", {"n_comp": ELEMENT_LIMIT + 1}),
    ],
)
def test_catalogue_refuses_over_budget_buffers_before_simulating(
    client: TestClient, name: str, parameters: dict[str, int]
) -> None:
    """Count each live model's constructor arrays, including dense kernels."""
    response = client.post(
        "/api/models/simulate",
        json={"name": name, "params": parameters, "duration": 1.0, "current": 0.25},
    )
    assert response.status_code == 422, response.text
    assert response.json()["detail"] == {
        "error": "invalid_model_input",
        "model": name,
        "field": "params",
        "reason": f"model buffers exceed the {ELEMENT_LIMIT} element limit",
    }


def test_single_simulation_may_use_the_complete_buffer_budget(client: TestClient) -> None:
    """Execute the actual attention update at the inclusive allocation limit."""
    window_size = ELEMENT_LIMIT - 4
    response = client.post(
        "/api/models/simulate",
        json={
            "name": HYBRID,
            "params": {"dim": 4, "window_size": window_size},
            "duration": 1.0,
            "current": 0.25,
        },
    )
    assert response.status_code == 200, response.text
    run = response.json()
    assert run["n_steps"] == 1
    assert run["initial_state"] == {"v": 0.0, "window_size": window_size}
    assert run["final_state"] == pytest.approx(
        {"v": 0.1953125 + 0.125 / window_size, "window_size": window_size}
    )


def test_model_admission_does_not_reserve_jobs_for_an_over_budget_run(
    client: TestClient,
) -> None:
    """Refuse the same invalid buffer before normal or hosted job reservation."""
    request = {
        "name": HYBRID,
        "params": {"window_size": ELEMENT_LIMIT},
        "current": 0.25,
        "duration": 1.0,
    }
    status_route = "/api/studio/jobs/status"
    initial = client.get(status_route)
    assert initial.status_code == 200, initial.text
    analysis = client.post("/api/analysis/jobs", json={"analysis": "simulate", "payload": request})
    assert analysis.status_code == 422, analysis.text
    assert analysis.json()["detail"] == {
        "error": "invalid_analysis_payload",
        "model": HYBRID,
        "field": "params",
        "reason": f"model buffers exceed the {ELEMENT_LIMIT} element limit",
    }
    hosted = client.post(
        "/api/studio/host-jobs", json={"operation": "simulate", "request": request}
    )
    assert hosted.status_code == 422, hosted.text
    assert client.get(status_route).json() == initial.json()


def _network(*, count: int) -> dict[str, Any]:
    """Build two populations that share the same configured model dimensions."""
    return {
        "populations": [
            {
                "id": label,
                "count": count,
                "type": "population",
                "model": HYBRID,
                "neuron_type": "excitatory",
                "params": {"dim": 16, "window_size": 1000},
                "drive": {"kind": "constant", "current": 0.25},
            }
            for label in ("east", "west")
        ],
        "projections": [],
        "duration": 1.0,
        "dt": 1.0,
    }


def test_graph_checks_the_sum_of_buffers_across_populations(client: TestClient) -> None:
    """Keep graph validation and durable admission in agreement about aggregate state."""
    graph = _network(count=1000)
    response = client.post("/api/graph/validate", json=graph)
    assert response.status_code == 200, response.text
    validation = response.json()
    assert validation["valid"] is False
    reason = f"Model buffers exceed the {ELEMENT_LIMIT} element limit across all populations"
    assert validation["issues"] == [{"field": "populations", "message": reason}]
    submitted = client.post("/api/graph/jobs", json=graph)
    assert submitted.status_code == 422, submitted.text
    assert submitted.json()["detail"]["field"] == "populations"
    assert client.get("/api/graph/jobs").json()["jobs"] == []

    run = client.post("/api/graph/simulate", json=_network(count=1))
    assert run.status_code == 200, run.text
    assert run.json()["success"] is True
    assert run.json()["n_steps"] == 1
    assert [population["events"]["step"] for population in run.json()["populations"]] == [[], []]
