# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio parameter sweeps refuse bounds without a span

"""A sweep whose bounds are equal is refused before anything runs.

A bifurcation sweep from 0 to 0, or a heatmap axis from -65 to -65, would run
every point on one parameter value and draw the repetition as a curve or a
grid. The running Studio application refuses it with 422 on the synchronous
routes, naming the axis, and on asynchronous job submission as an invalid
analysis payload, recording no job. Bounds given in descending order still
describe a span and are run.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest
from starlette.testclient import TestClient

from sc_neurocore.studio.app import create_app
from sc_neurocore.studio.platform import StudioRuntimeSettings
from tests.studio_endpoints_support import MODEL

BIFURCATION: dict[str, Any] = {
    "model_name": MODEL,
    "duration": 20.0,
    "current": 10.0,
    "params": {"v_rest": -65.0},
    "sweep_param": "v_rest",
    "sweep_min": -75.0,
    "sweep_max": -55.0,
    "sweep_steps": 5,
}
HEATMAP: dict[str, Any] = {
    "model_name": MODEL,
    "duration": 20.0,
    "current": 10.0,
    "param_x": "v_rest",
    "x_min": -75.0,
    "x_max": -55.0,
    "x_steps": 3,
    "param_y": "v_reset",
    "y_min": -80.0,
    "y_max": -70.0,
    "y_steps": 3,
}

STREAMED: dict[str, Any] = {
    "model_name": "AdExNeuron",
    "param_x": "a",
    "x_min": 1.0,
    "x_max": 4.0,
    "x_steps": 3,
    "param_y": "b",
    "y_min": 1.0,
    "y_max": 4.0,
    "y_steps": 3,
    "duration": 5.0,
}


@pytest.fixture
def studio(tmp_path: Path) -> Iterator[tuple[TestClient, Path]]:
    """Run the actual Studio application with its job ledger in this test's directory."""
    root = tmp_path / "jobs"
    with TestClient(
        create_app(StudioRuntimeSettings(job_root_path=str(root))),
        base_url="http://127.0.0.1",
        headers={"sec-fetch-site": "none"},
    ) as client:
        yield client, root


def _refusal(response: Any, axis: str) -> None:
    """Assert the synchronous route's 422, which names the axis without a span."""
    assert response.status_code == 422, response.text
    (error,) = response.json()["detail"]
    assert error["loc"] == ["body"]
    assert error["msg"] == (
        f"Value error, {axis} axis bounds must differ: equal minimum and maximum would run "
        f"every point of the {axis} axis on one parameter value"
    )


def _job_refusal(response: Any, axis: str) -> None:
    """Assert job submission's 422, which names the axis without a span too."""
    assert response.status_code == 422, response.text
    assert response.json()["detail"] == {
        "error": "invalid_analysis_payload",
        "reason": (
            f"{axis} axis bounds must differ: equal minimum and maximum would run "
            f"every point of the {axis} axis on one parameter value"
        ),
    }


def _jobs(root: Path) -> int:
    """Return the number of jobs the ledger holds, or 0 when no ledger exists."""
    ledger = root / "job_ledger.sqlite3"
    if not ledger.exists():
        return 0
    with closing(sqlite3.connect(f"file:{ledger}?mode=ro", uri=True)) as connection:
        count: int = connection.execute("SELECT COUNT(*) FROM jobs").fetchone()[0]
    return count


@pytest.mark.parametrize("bound", [0.0, -65.0])
def test_a_bifurcation_sweep_without_span_is_refused(
    studio: tuple[TestClient, Path], bound: float
) -> None:
    """Equal sweep bounds are refused on the route and on job submission, and nothing runs."""
    client, root = studio
    payload = {**BIFURCATION, "sweep_min": bound, "sweep_max": bound}
    _refusal(client.post("/api/bifurcation", json=payload), "sweep")
    _job_refusal(
        client.post("/api/analysis/jobs", json={"analysis": "bifurcation", "payload": payload}),
        "sweep",
    )
    assert _jobs(root) == 0


@pytest.mark.parametrize("axis", ["x", "y"])
def test_a_heatmap_axis_without_span_is_refused(studio: tuple[TestClient, Path], axis: str) -> None:
    """An axis with equal bounds is refused and named, on the route and on job submission."""
    client, root = studio
    payload = {**HEATMAP, f"{axis}_min": -70.0, f"{axis}_max": -70.0}
    _refusal(client.post("/api/heatmap", json=payload), axis)
    _job_refusal(
        client.post("/api/analysis/jobs", json={"analysis": "heatmap", "payload": payload}),
        axis,
    )
    assert _jobs(root) == 0


def test_descending_bounds_are_a_sweep_and_run(studio: tuple[TestClient, Path]) -> None:
    """Bounds in descending order still span a range, so the sweep runs."""
    client, _root = studio
    payload = {**BIFURCATION, "sweep_min": -55.0, "sweep_max": -75.0}
    response = client.post("/api/bifurcation", json=payload)
    assert response.status_code == 200, response.text
    values = response.json()["param_values"]
    assert values[0] == pytest.approx(-55.0) and values[-1] == pytest.approx(-75.0)


def test_descending_heatmap_axes_are_a_grid_and_run(studio: tuple[TestClient, Path]) -> None:
    """Axes in descending order still span ranges, so the heatmap runs over both."""
    client, _root = studio
    payload = {**HEATMAP, "x_min": -55.0, "x_max": -75.0, "y_min": -70.0, "y_max": -80.0}
    response = client.post("/api/heatmap", json=payload)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["x_values"] == pytest.approx([-55.0, -65.0, -75.0])
    assert body["y_values"] == pytest.approx([-70.0, -75.0, -80.0])


def _streamed(client: TestClient, config: dict[str, Any]) -> dict[str, Any]:
    """Return the last frame of a heatmap on the live connection."""
    with client.websocket_connect(
        "ws://127.0.0.1:8001/ws/progress", headers={"origin": "http://127.0.0.1:8001"}
    ) as socket:
        socket.send_json({"op": "heatmap", "config": config})
        while (frame := socket.receive_json())["type"] in ("progress", "heartbeat"):
            pass
    return dict(frame)


@pytest.mark.parametrize("axis", ["x", "y"])
def test_a_streamed_heatmap_axis_without_span_is_refused(
    studio: tuple[TestClient, Path], axis: str
) -> None:
    """The live connection names the axis as the route does and starts no point."""
    client, _ = studio
    config = {**STREAMED, f"{axis}_min": 2.0, f"{axis}_max": 2.0}
    frame = _streamed(client, config)
    assert (frame["type"], frame["msg"]) == ("error", "Invalid request")
    assert frame["detail"] == {
        "error": "invalid_request",
        "reason": (
            f"{axis} axis bounds must differ: equal minimum and maximum would run "
            f"every point of the {axis} axis on one parameter value"
        ),
    }


@pytest.mark.parametrize("axis", ["x", "y"])
def test_a_streamed_axis_of_one_step_needs_no_span(
    studio: tuple[TestClient, Path], axis: str
) -> None:
    """One value repeats nothing: the stream measures the row or column of the other axis."""
    client, _ = studio
    config = {**STREAMED, f"{axis}_min": 2.0, f"{axis}_max": 2.0, f"{axis}_steps": 1}
    frame = _streamed(client, config)
    assert frame["type"] == "complete", frame
    result = frame["result"]
    assert result[f"{axis}_values"] == [2.0]
    assert result["total_points"] == 3
