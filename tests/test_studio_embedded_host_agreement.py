# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Agreement of the embedded host with the Studio page

"""Run one experiment for the Studio page and for an embedding host and compare the records.

The page asks the simulation route, and the host submits a job that runs in a process of its own.
Both have to report the same samples, the same events and the same seed.
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from starlette.testclient import TestClient

from sc_neurocore.studio.app import create_app
from sc_neurocore.studio.platform import StudioRuntimeSettings
from sc_neurocore.studio.replay_pack import build_replay_pack, replay_pack
from tools.host_limits import time_limit

_PAGE = "/api/models/simulate"
_HOST = "/api/studio/host-jobs"
_LARGEST_SEED = 2**63 - 1

#: Each request with the samples in which the model fires; None when the seed decides.
_EXPERIMENTS: dict[str, tuple[dict[str, Any], list[int] | None]] = {
    # The unit vectors are silent at zero drive, which older versions counted as events.
    "competing units at rest": (
        {"model_name": "LeakyCompeteFireNeuron", "current": 0.0, "duration": 10.0},
        [],
    ),
    "a graded column": ({"model_name": "JansenRitUnit", "current": 1.0, "duration": 0.5}, []),
    "a paired rate": ({"model_name": "WilsonCowanUnit", "current": 1.0, "duration": 0.5}, []),
    "a field": ({"model_name": "AmariNeuralField", "current": 1.0, "duration": 2.5}, []),
    "calcium": ({"model_name": "AstrocyteModel", "current": 1.0, "duration": 50.0}, []),
    "released calcium": (
        {
            "model_name": "AstrocyteNeuron",
            "params": {"ca_threshold": 0.0},
            "current": 1.0,
            "duration": 50.0,
        },
        [0, 1, 2, 3, 4],
    ),
    **{
        f"{model} with seed {seed}": (
            {"model_name": model, "dt": 0.1, "duration": 0.3, "current": 2.0, "seed": seed},
            None,
        )
        for model in ("HuberBraunNeuron", "StochasticIFNeuron")
        for seed in (0, 2**53 + 1, _LARGEST_SEED)
    },
}


@pytest.fixture(scope="module")
def client(tmp_path_factory: pytest.TempPathFactory) -> Iterator[TestClient]:
    """Serve one Studio to the page and to the host."""
    folder: Path = tmp_path_factory.mktemp("embedded")
    settings = StudioRuntimeSettings(
        job_root_path=str(folder / "jobs"), audit_log_path=str(folder / "audit.jsonl")
    )
    with TestClient(
        create_app(settings), base_url="http://127.0.0.1", headers={"sec-fetch-site": "none"}
    ) as connection:
        yield connection


@pytest.fixture(scope="module")
def hosted(client: TestClient) -> dict[str, dict[str, Any]]:
    """Return the result of every experiment that the host submitted."""
    jobs = {}
    for name, (request, _events) in _EXPERIMENTS.items():
        submitted = client.post(_HOST, json={"operation": "simulate", "request": request})
        assert submitted.status_code == 200, submitted.text
        jobs[name] = submitted.json()["job_id"]
    results = {}
    deadline = time.monotonic() + time_limit(600)
    while jobs:
        for name, job_id in list(jobs.items()):
            record = client.get(f"/api/studio/jobs/{job_id}").json()
            assert record["status"] in {"pending", "running", "completed"}, record
            if record["status"] == "completed":
                results[name] = record["result"]
                del jobs[name]
        assert time.monotonic() < deadline, f"The host still waits for {sorted(jobs)}"
        time.sleep(0.05)
    return results


@pytest.mark.parametrize("name", _EXPERIMENTS)
def test_the_page_and_the_host_record_the_same_experiment(
    client: TestClient, hosted: dict[str, dict[str, Any]], name: str
) -> None:
    """Samples, events, statistics and the identity of the experiment are equal."""
    request, events = _EXPERIMENTS[name]
    answer = client.post(_PAGE, json=request)
    assert answer.status_code == 200, answer.text
    page, host = answer.json(), hosted[name]

    for part in ("raw", "spikes", "spike_count", "stats", "initial_state", "final_state"):
        assert host[part] == page[part], part
    for part in ("experiment_sha256", "parameters", "randomness", "clock"):
        assert host["experiment"].get(part) == page["experiment"].get(part), part
    if events is None:
        assert host["experiment"]["randomness"]["seed"] == request["seed"]
    else:
        assert host["raw"]["spike_indices"] == host["spikes"] == events


def test_a_replay_pack_reproduces_what_the_host_ran(hosted: dict[str, dict[str, Any]]) -> None:
    """The pack of a seeded experiment holds the identity that the host reported."""
    name = f"StochasticIFNeuron with seed {_LARGEST_SEED}"
    request = dict(_EXPERIMENTS[name][0])
    pack = build_replay_pack({"name": request.pop("model_name"), **request})

    assert pack["experiment_sha256"] == hosted[name]["experiment"]["experiment_sha256"]
    assert pack["expectation"]["spikes"] == hosted[name]["spikes"]
    assert replay_pack(pack, tolerance=0.0)["verdict"] == "match"


@pytest.mark.parametrize(
    ("field", "request_body"),
    [
        ("seed", {"model_name": "HuberBraunNeuron", "dt": 0.1, "trial": "replay"}),
        ("seed", {"model_name": "StochasticIFNeuron", "dt": 0.1, "seed": -1}),
        ("dt", {"model_name": "HodgkinHuxleyNeuron", "dt": 0.1, "duration": 5.0}),
        ("duration", {"model_name": "AstrocyteModel", "duration": 1.0}),
    ],
    ids=["no seed", "seed out of range", "clock of a macro step", "shorter than one step"],
)
def test_the_host_refuses_what_the_page_refuses(
    client: TestClient, field: str, request_body: dict[str, Any]
) -> None:
    """A request of an older project gets the same reason, and no job is made for it."""
    before = client.get("/api/studio/jobs").json()

    page = client.post(_PAGE, json=request_body)
    host = client.post(_HOST, json={"operation": "simulate", "request": request_body})

    assert (page.status_code, host.status_code) == (422, 422), (page.text, host.text)
    answered, refused = page.json()["detail"], host.json()["detail"]
    if isinstance(answered, list):
        # The route of the page names the fault of a schema in the form of its framework.
        assert answered[0]["loc"][-1] == refused["field"] == field
        assert "greater than or equal to 0" in refused["reason"]
    else:
        assert (answered["field"], answered["reason"]) == (field, refused["reason"])
        assert refused["field"] == field
    assert client.get("/api/studio/jobs").json() == before
