# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio training ownership authz and per-subscriber SSE fan-out tests

"""Answer a training run to its owner, and tell each reader of its stream everything.

Every run is a real one, started over HTTP by an account of the Studio or in this process.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import cast

from starlette.testclient import TestClient

from sc_neurocore.studio.app import create_app
from sc_neurocore.studio.platform import StudioRuntimeSettings
from sc_neurocore.studio.platform.jobs import StudioJobManager
from sc_neurocore.studio.training import (
    export_training_checkpoint,
    start_training,
    stream_metrics,
)
from tools.host_limits import time_limit


#: The smallest run that the training contract admits.
_CONFIG: dict[str, object] = {
    "dataset": "synthetic",
    "epochs": 1,
    "batch_size": 64,
    "hidden": [4],
    "timesteps": 1,
}


def _decode_sse(frame: str) -> dict[str, object]:
    """Decode one SSE data frame into a JSON dictionary."""
    return cast(dict[str, object], json.loads(frame.removeprefix("data: ").strip()))


def _policy_app_and_client(tmp_path: Path) -> tuple[StudioJobManager, TestClient]:
    """Create a policy-enforced Studio app with alice, bob, and admin accounts.

    Parameters
    ----------
    tmp_path : Path
        Temporary test root directory.

    Returns
    -------
    tuple of StudioJobManager and TestClient
        Backing job manager and real HTTP test client.
    """
    identities = tmp_path / "identities.json"
    identities.write_text(
        json.dumps(
            {
                "schema_version": "sc-neurocore.studio.identity.v1",
                "service_accounts": [
                    {
                        "principal_id": "alice",
                        "roles": ["studio.viewer"],
                        "token_sha256": hashlib.sha256(b"alice-secret").hexdigest(),
                    },
                    {
                        "principal_id": "bob",
                        "roles": ["studio.viewer"],
                        "token_sha256": hashlib.sha256(b"bob-secret").hexdigest(),
                    },
                    {
                        "principal_id": "admin-op",
                        "roles": ["studio.admin", "studio.viewer"],
                        "token_sha256": hashlib.sha256(b"admin-secret").hexdigest(),
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    settings = StudioRuntimeSettings(
        job_root_path=str(tmp_path / "jobs"),
        enforce_route_policies=True,
        identity_file_path=str(identities),
        allow_header_principal=False,
        job_default_timeout_seconds=time_limit(120),
    )
    app = create_app(settings)
    manager = cast(StudioJobManager, app.state.studio_job_manager)
    client = TestClient(app, base_url="http://127.0.0.1", headers={"sec-fetch-site": "none"})
    return manager, client


def _auth(token: str, *, request_id: str | None = None) -> dict[str, str]:
    """Return bearer authentication headers with optional request identifier."""
    headers = {"authorization": f"Bearer {token}"}
    if request_id is not None:
        headers["x-request-id"] = request_id
    return headers


def test_training_start_records_authenticated_actor_owner_and_request_id(tmp_path: Path) -> None:
    """POST /api/training/start persists the authenticated actor and request ID, not a static owner."""
    manager, client = _policy_app_and_client(tmp_path)
    try:
        response = client.post(
            "/api/training/start",
            json={"epochs": 1, "dataset": "synthetic", "batch_size": 32, "timesteps": 4},
            headers=_auth("alice-secret", request_id="req-alice-train-01"),
        )
        assert response.status_code == 200
        job_id = response.json()["job_id"]
        record = manager.record(job_id)
        assert record.owner == "alice"
        assert record.owner != "studio-training"
        assert record.request_id is not None
        client.post("/api/training/stop", json={"job_id": job_id}, headers=_auth("alice-secret"))
        manager.wait(job_id, timeout_seconds=time_limit(300))
    finally:
        manager.close()


def test_a_run_answers_only_its_owner_and_an_administrator(tmp_path: Path) -> None:
    """A foreign run is listed, read, exported, streamed and stopped by nobody else.

    A foreign identifier is answered like one that was never given, so it tells nothing.
    The run of a caller without an account belongs to no account.
    """
    manager, client = _policy_app_and_client(tmp_path)
    alice, bob, admin = (_auth(f"{name}-secret") for name in ("alice", "bob", "admin"))

    def start(headers: dict[str, str], **changes: object) -> str:
        """Start a real run over HTTP and return its identifier."""
        started = client.post("/api/training/start", json={**_CONFIG, **changes}, headers=headers)
        assert started.status_code == 200, started.text
        return str(started.json()["job_id"])

    def listed(headers: dict[str, str]) -> set[str]:
        """Return the identifiers that the caller is shown."""
        return {row["job_id"] for row in client.get("/api/training/jobs", headers=headers).json()}

    def answers(job_id: str, headers: dict[str, str]) -> list[int]:
        """Return the status of every route that reads a run."""
        return [
            client.get(f"/api/training/{route}/{job_id}", headers=headers).status_code
            for route in ("status", "checkpoint", "stream")
        ]

    live = ""
    try:
        done, foreign = start(alice), start(bob)
        nobody = str(start_training(_CONFIG, manager)["job_id"])
        for job_id in (done, foreign, nobody):
            assert manager.wait(job_id, timeout_seconds=time_limit(300)).status == "completed"
        live = start(alice, epochs=1000)

        assert listed(bob) == {foreign}
        assert listed(alice) == {done, live}
        assert listed(admin) == {done, foreign, nobody, live}

        for job_id in (done, live, nobody, "sj_0000000000000000"):
            assert answers(job_id, bob) == [404, 404, 404]
            stop = client.post("/api/training/stop", json={"job_id": job_id}, headers=bob)
            assert stop.status_code == 404
        assert manager.record(live).status in ("pending", "running")

        for headers in (alice, admin):
            assert answers(done, headers) == [200, 200, 200]
            stream = client.get(f"/api/training/stream/{done}", headers=headers)
            assert _events(stream.text.split("\n\n")[:-1])[-1]["event"] == "completed"
        stop = client.post("/api/training/stop", json={"job_id": live}, headers=admin)
        assert stop.json() == {"job_id": live, "status": "stopping"}
        assert manager.wait(live, timeout_seconds=time_limit(300)).status == "cancelled"
    finally:
        if live:
            manager.cancel(live)
        manager.close()


def _run() -> str:
    """Start a short run of three epochs in this process and return its identifier."""
    return str(start_training({**_CONFIG, "epochs": 3})["job_id"])


def _events(frames: Iterable[str]) -> list[dict[str, object]]:
    """Return the events of the frames without the heartbeats between them."""
    decoded = map(_decode_sse, frames)
    return [event for event in decoded if event["event"] != "heartbeat"]


def _first_event(frames: Iterator[str]) -> dict[str, object]:
    """Return the first event of a stream that is no heartbeat."""
    return next(event for event in map(_decode_sse, frames) if event["event"] != "heartbeat")


def test_two_readers_receive_every_event_of_one_run() -> None:
    """Neither reader takes an event from the other, and both see the run end."""
    job_id = _run()
    readers = [stream_metrics(job_id), stream_metrics(job_id)]
    first, second = ([_first_event(reader), *_events(reader)] for reader in readers)
    assert [event["event"] for event in first] == ["config", *["epoch"] * 3, "completed"]
    assert first == second


def test_a_run_of_this_process_is_exported_without_a_server() -> None:
    """The caller who began the run reads its configuration and its metrics when it has ended."""
    job_id = _run()
    completed = _events(stream_metrics(job_id))[-1]
    exported = export_training_checkpoint(job_id)
    assert exported["job_id"] == job_id
    assert (exported["status"], exported["config"]["epochs"]) == ("completed", 3)
    assert exported["final_metrics"] == completed["data"]


def test_a_reader_that_leaves_takes_nothing_from_the_others() -> None:
    """The other reader sees the whole run, and one late reader is told it once more."""
    job_id = _run()
    leaving, staying = stream_metrics(job_id), stream_metrics(job_id)
    assert _first_event(leaving) == (start := _first_event(staying))
    leaving.close()
    events = [start, *_events(staying)]
    assert [event["event"] for event in events] == ["config", *["epoch"] * 3, "completed"]
    assert _events(stream_metrics(job_id)) == events
    assert _events(stream_metrics(job_id)) == []


def test_a_run_whose_record_is_purged_stays_with_its_owner(tmp_path: Path) -> None:
    """The server that started a run still knows it without a record, and only for its owner."""
    manager, client = _policy_app_and_client(tmp_path)
    alice, bob = _auth("alice-secret"), _auth("bob-secret")
    try:
        started = client.post(
            "/api/training/start",
            json=_CONFIG,
            headers=alice,
        )
        assert started.status_code == 200, started.text
        job_id = started.json()["job_id"]
        manager.wait(job_id, timeout_seconds=time_limit(300))
        recorded = client.get(f"/api/training/status/{job_id}", headers=alice).json()
        assert recorded["status"] == "completed", recorded
        ended = client.post("/api/training/stop", json={"job_id": job_id}, headers=alice)
        assert ended.json() == {"job_id": job_id, "status": "completed"}

        manager.purge_terminal_record(job_id)

        remembered = client.get(f"/api/training/status/{job_id}", headers=alice).json()
        assert remembered["final_metrics"] == recorded["final_metrics"]
        for path in ("status", "checkpoint", "stream"):
            refused = client.get(f"/api/training/{path}/{job_id}", headers=bob)
            assert refused.status_code == 404, path
        refused = client.post("/api/training/stop", json={"job_id": job_id}, headers=bob)
        assert refused.status_code == 404
        exported = client.get(f"/api/training/checkpoint/{job_id}", headers=alice)
        assert exported.json()["config"]["hidden"] == [4], exported.text
    finally:
        manager.close()
