# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests that a Studio route says why it refuses an equation

"""Check that the author of an equation reads what to repair, on every route that runs one."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from sc_neurocore.studio.app import create_app
from sc_neurocore.studio.platform.settings import StudioRuntimeSettings

RUN = {"equations": ["dv/dt = -v / tau + I"], "params": {"tau": 5.0}, "duration": 2.0}
SWEEP = {"sweep_param": "tau", "sweep_min": 4.0, "sweep_max": 6.0}
PLANE = {"param_x": "tau", "x_min": 4.0, "x_max": 6.0, "param_y": "g", "y_min": 1.0, "y_max": 2.0}

ROUTES: list[tuple[str, dict[str, object]]] = [
    ("/api/simulate", {}),
    ("/api/classify", {}),
    ("/api/fi-curve", {}),
    ("/api/freq-response", {}),
    ("/api/sensitivity", {}),
    ("/api/bifurcation", SWEEP),
    ("/api/heatmap", {**PLANE, "params": {"tau": 5.0, "g": 1.0}}),
    ("/api/export/replay-pack", {"mode": "ode"}),
    ("/api/export/replay-notebook", {"mode": "ode"}),
]


@pytest.fixture(scope="module")
def client(tmp_path_factory: pytest.TempPathFactory) -> Iterator[TestClient]:
    """Run the Studio with a job folder of its own."""
    root: Path = tmp_path_factory.mktemp("reasons")
    settings = StudioRuntimeSettings(
        job_root_path=str(root / "jobs"), audit_log_path=str(root / "audit.jsonl")
    )
    with TestClient(
        create_app(settings), base_url="http://127.0.0.1", headers={"sec-fetch-site": "none"}
    ) as running:
        yield running


@pytest.mark.parametrize(("route", "extra"), ROUTES, ids=[route for route, _ in ROUTES])
def test_every_route_that_runs_an_equation_says_why_it_does_not(
    client: TestClient, route: str, extra: dict[str, object]
) -> None:
    """The whole request is answered, and the broken one with the reason of the reader."""
    whole = {**RUN, **extra}
    answered = client.post(route, json=whole)
    assert answered.status_code == 200, answered.text
    refused = client.post(route, json={**whole, "equations": ["dv/dt = -v / tau + open(I)"]})
    assert refused.status_code == 422
    assert refused.json() == {"detail": "Blocked function 'open' in equation: '-v / tau + open(I)'"}


@pytest.mark.parametrize(
    ("part", "reason"),
    [
        ({"equations": ["dv/dt = (("]}, "Invalid equation syntax: '(('"),
        ({"threshold": "v >"}, "Invalid equation syntax: 'v >'"),
        ({"threshold": "v > 1", "reset": "v = 0 0"}, "Invalid equation syntax: '0 0'"),
        ({"equations": ["dv/dt = 'v'"]}, "Blocked string constant in equation: \"'v'\""),
        (
            {"equations": ["dv/dt = v.real.x"]},
            "Attribute 'x' is not part of the equation grammar: 'v.real.x'",
        ),
    ],
)
def test_the_reason_quotes_the_text_to_repair(
    client: TestClient, part: dict[str, object], reason: str
) -> None:
    """Equation, threshold and reset are quoted as they were written."""
    refused = client.post("/api/simulate", json={**RUN, **part})
    assert (refused.status_code, refused.json()) == (422, {"detail": reason})
