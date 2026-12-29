# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio training ownership authz and per-subscriber SSE fan-out tests

"""Verify owner-or-admin training authorisation and non-destructive SSE fan-out.

Tests run against the real FastAPI Studio application, real policy gateway,
real SQLite job ledger, and real multi-threaded SSE subscribers without test
doubles.
"""

from __future__ import annotations

from collections.abc import Generator
import hashlib
import json
import queue
import threading
import time
from pathlib import Path
from typing import cast

from starlette.testclient import TestClient

from sc_neurocore.studio._training_control import (
    _export_training_checkpoint,
    _get_registered_job,
    _get_training_status,
    _list_jobs,
    _start_training,
    _stop_training,
)
from sc_neurocore.studio._training_events import (
    _event_from_platform_record,
)
from sc_neurocore.studio._training_stream import _event_from_proxy, _stream_metrics
from sc_neurocore.studio.app import create_app
from sc_neurocore.studio.platform import StudioRuntimeSettings
from sc_neurocore.studio.platform.jobs import StudioJobContext, StudioJobManager
from sc_neurocore.studio.training import (
    TrainingJob,
    _register_job,
    stream_metrics,
)
from tools.host_limits import time_limit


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
        manager._ledger.close()


def test_cross_user_idor_blocked_across_jobs_status_checkpoint_stop_and_stream(
    tmp_path: Path,
) -> None:
    """Non-admin users cannot list, inspect, checkpoint, stop, or stream another user's training job."""
    manager, client = _policy_app_and_client(tmp_path)
    release_alice = threading.Event()
    alice_started = threading.Event()

    def _running_task(context: StudioJobContext) -> dict[str, object]:
        alice_started.set()
        while not release_alice.wait(0.02):  # expires: asks again whether to end
            context.check_cancelled()
        return {"final_metrics": {"train_accuracy": 0.9}, "training_status": "completed"}

    alice_live_id: str | None = None
    try:
        alice_done = manager.submit(
            kind="training",
            owner="alice",
            request_id="req-alice-done",
            task=lambda _ctx: {"final_metrics": {"val_accuracy": 0.85}},
        )
        alice_live = manager.submit(
            kind="training",
            owner="alice",
            request_id="req-alice-live",
            task=_running_task,
        )
        alice_live_id = alice_live.job_id
        bob_done = manager.submit(
            kind="training",
            owner="bob",
            request_id="req-bob-done",
            task=lambda _ctx: {"final_metrics": {"val_accuracy": 0.72}},
        )
        legacy_done = manager.submit(
            kind="training",
            owner="studio-training",
            request_id=None,
            task=lambda _ctx: {"final_metrics": {"val_accuracy": 0.61}},
        )
        _register_job(TrainingJob({"epochs": 1, "dataset": "synthetic"}, job_id=alice_done.job_id))
        _register_job(TrainingJob({"epochs": 1, "dataset": "synthetic"}, job_id=bob_done.job_id))
        _register_job(TrainingJob({"epochs": 1, "dataset": "synthetic"}, job_id=legacy_done.job_id))

        assert (
            manager.wait(alice_done.job_id, timeout_seconds=time_limit(300)).status == "completed"
        )
        assert manager.wait(bob_done.job_id, timeout_seconds=time_limit(300)).status == "completed"
        assert (
            manager.wait(legacy_done.job_id, timeout_seconds=time_limit(300)).status == "completed"
        )
        assert alice_started.wait(time_limit(300))

        # Listing is strictly actor-scoped for non-admins and full for admins
        bob_jobs = client.get("/api/training/jobs", headers=_auth("bob-secret"))
        assert bob_jobs.status_code == 200
        assert {row["job_id"] for row in bob_jobs.json()} == {bob_done.job_id}

        alice_jobs = client.get("/api/training/jobs", headers=_auth("alice-secret"))
        assert alice_jobs.status_code == 200
        assert {row["job_id"] for row in alice_jobs.json()} == {
            alice_done.job_id,
            alice_live.job_id,
        }

        admin_jobs = client.get("/api/training/jobs", headers=_auth("admin-secret"))
        assert admin_jobs.status_code == 200
        assert {row["job_id"] for row in admin_jobs.json()} == {
            alice_done.job_id,
            alice_live.job_id,
            bob_done.job_id,
            legacy_done.job_id,
        }

        # Bob is refused (HTTP 404, no existence oracle) on Alice's and legacy jobs
        for forbidden_id in (alice_done.job_id, alice_live.job_id, legacy_done.job_id):
            assert (
                client.get(
                    f"/api/training/status/{forbidden_id}", headers=_auth("bob-secret")
                ).status_code
                == 404
            )
            assert (
                client.get(
                    f"/api/training/checkpoint/{forbidden_id}", headers=_auth("bob-secret")
                ).status_code
                == 404
            )
            assert (
                client.get(
                    f"/api/training/stream/{forbidden_id}", headers=_auth("bob-secret")
                ).status_code
                == 404
            )
            assert (
                client.post(
                    "/api/training/stop",
                    json={"job_id": forbidden_id},
                    headers=_auth("bob-secret"),
                ).status_code
                == 404
            )

        # Verify nonexistent stream gives the exact same 404 for Bob (no existence oracle)
        assert (
            client.get(
                "/api/training/stream/sj_0000000000000000", headers=_auth("bob-secret")
            ).status_code
            == 404
        )

        # Alice's live job MUST still be running despite Bob's stop attempt
        assert manager.record(alice_live.job_id).status == "running"

        # Alice can inspect, checkpoint, and stream her own job
        assert (
            client.get(
                f"/api/training/status/{alice_done.job_id}", headers=_auth("alice-secret")
            ).status_code
            == 200
        )
        assert (
            client.get(
                f"/api/training/checkpoint/{alice_done.job_id}", headers=_auth("alice-secret")
            ).status_code
            == 200
        )
        alice_stream = client.get(
            f"/api/training/stream/{alice_done.job_id}", headers=_auth("alice-secret")
        )
        assert alice_stream.status_code == 200
        assert _decode_sse(alice_stream.text)["event"] == "completed"

        # Admin can inspect, checkpoint, stream, and stop Alice's jobs
        assert (
            client.get(
                f"/api/training/status/{alice_done.job_id}", headers=_auth("admin-secret")
            ).status_code
            == 200
        )
        assert (
            client.get(
                f"/api/training/checkpoint/{alice_done.job_id}", headers=_auth("admin-secret")
            ).status_code
            == 200
        )
        admin_stream = client.get(
            f"/api/training/stream/{alice_done.job_id}", headers=_auth("admin-secret")
        )
        assert admin_stream.status_code == 200
        assert _decode_sse(admin_stream.text)["event"] == "completed"

        admin_stop = client.post(
            "/api/training/stop",
            json={"job_id": alice_live.job_id},
            headers=_auth("admin-secret"),
        )
        assert admin_stop.status_code == 200
        assert admin_stop.json()["status"] == "stopping"
    finally:
        release_alice.set()
        if alice_live_id is not None:
            manager.wait(alice_live_id, timeout_seconds=time_limit(300))
        manager._ledger.close()


def test_concurrent_sse_subscribers_receive_independent_complete_streams() -> None:
    """Two concurrent SSE subscribers both receive every event without stealing from each other."""
    job = TrainingJob({"epochs": 3, "dataset": "synthetic"}, job_id="sj_fanout_live_01")
    job.status = "running"
    _register_job(job)

    sub_a_events: list[dict[str, object]] = []
    sub_b_events: list[dict[str, object]] = []
    ready_a = threading.Event()
    ready_b = threading.Event()

    def _consume(out: list[dict[str, object]], ready: threading.Event) -> None:
        gen = stream_metrics(job.id)
        try:
            ready.set()
            for frame in gen:
                event = _decode_sse(frame)
                if event.get("event") != "heartbeat":
                    out.append(event)
        finally:
            gen.close()

    t_a = threading.Thread(target=_consume, args=(sub_a_events, ready_a), daemon=True)
    t_b = threading.Thread(target=_consume, args=(sub_b_events, ready_b), daemon=True)
    t_a.start()
    t_b.start()
    assert ready_a.wait(time_limit(300)) and ready_b.wait(time_limit(300))

    # Wait until both subscribers have registered on the job before emitting live epochs
    deadline = time.monotonic() + time_limit(300)
    while len(job._event_hub.subscribers) < 2:
        assert time.monotonic() < deadline
        time.sleep(0.01)

    job._emit("config", {"job_id": job.id, "n_epochs": 3})
    for epoch in range(3):
        job._emit("epoch", {"epoch": epoch, "train_loss": 0.5 - 0.1 * epoch})
    job.status = "completed"
    job._emit("completed", {"train_accuracy": 0.95})

    t_a.join(timeout=time_limit(300))
    t_b.join(timeout=time_limit(300))
    assert not t_a.is_alive() and not t_b.is_alive()

    expected_types = ["config", "epoch", "epoch", "epoch", "completed"]
    assert [ev["event"] for ev in sub_a_events] == expected_types
    assert [ev["event"] for ev in sub_b_events] == expected_types
    assert [ev["data"] for ev in sub_a_events] == [ev["data"] for ev in sub_b_events]
    assert len(job._event_hub.subscribers) == 0


def test_sse_early_disconnect_unsubscribes_cleanly_without_affecting_other_subscribers() -> None:
    """Closing one SSE subscriber early removes its queue while other subscribers keep streaming."""
    job = TrainingJob({"epochs": 2, "dataset": "synthetic"}, job_id="sj_fanout_close_01")
    job.status = "running"
    _register_job(job)

    gen_a = stream_metrics(job.id)
    gen_b = stream_metrics(job.id)
    job._emit("config", {"job_id": job.id})
    assert _decode_sse(next(gen_a))["event"] == "config"
    assert _decode_sse(next(gen_b))["event"] == "config"

    gen_a.close()
    assert len(job._event_hub.subscribers) == 1

    job._emit("epoch", {"epoch": 0})
    job.status = "completed"
    job._emit("completed", {"train_accuracy": 0.9})

    rest_b = [_decode_sse(frame) for frame in gen_b]
    assert [ev["event"] for ev in rest_b] == ["epoch", "completed"]
    assert len(job._event_hub.subscribers) == 0


def test_in_memory_training_control_enforces_owner_or_admin() -> None:
    """In-memory legacy training helpers enforce actor ownership when is_admin is False."""
    alice_job = TrainingJob(
        {"epochs": 1, "dataset": "synthetic"},
        job_id="sj_mem_alice_01",
    )
    alice_job.owner = "alice"
    alice_job.status = "running"
    _register_job(alice_job)

    # Bob cannot see, inspect, checkpoint, stop, or stream Alice's in-memory job
    assert all(row["job_id"] != alice_job.id for row in _list_jobs(actor="bob", is_admin=False))
    assert "error" in _get_training_status(alice_job.id, actor="bob", is_admin=False)
    assert "error" in _export_training_checkpoint(alice_job.id, actor="bob", is_admin=False)
    assert "error" in _stop_training(alice_job.id, actor="bob", is_admin=False)
    assert not alice_job._stop_requested()
    bob_stream = [
        _decode_sse(frame) for frame in _stream_metrics(alice_job.id, actor="bob", is_admin=False)
    ]
    assert bob_stream == [{"event": "error", "data": {"message": "Job not found"}}]

    # Alice and admin can inspect and stop Alice's in-memory job
    assert any(row["job_id"] == alice_job.id for row in _list_jobs(actor="alice", is_admin=False))
    assert (
        _get_training_status(alice_job.id, actor="alice", is_admin=False)["job_id"] == alice_job.id
    )
    assert (
        _export_training_checkpoint(alice_job.id, actor="alice", is_admin=False)["job_id"]
        == alice_job.id
    )
    assert _stop_training(alice_job.id, actor="alice", is_admin=False)["status"] == "stopping"
    assert alice_job._stop_requested()


def test_legacy_thread_start_stamps_owner_and_fail_closed_defaults() -> None:
    """Legacy-thread start stamps job.owner and non-admin None actor fails closed."""
    from sc_neurocore.studio._training_control import _training_job_accessible
    from sc_neurocore.studio._training_events import _owner_allowed

    assert not _owner_allowed("alice", actor=None, is_admin=False)
    assert not _owner_allowed("alice", actor="bob")
    assert _owner_allowed("alice", actor="alice")
    assert _owner_allowed("alice", actor=None, is_admin=True)

    started = _start_training(
        {"epochs": 1, "dataset": "synthetic", "batch_size": 32, "timesteps": 4},
        job_manager=None,
        owner="alice",
    )
    job_id = started["job_id"]
    job = _get_registered_job(job_id)
    assert job is not None
    assert job.owner == "alice"
    assert _training_job_accessible(job_id, None, actor="alice")
    assert not _training_job_accessible(job_id, None, actor="bob")
    assert not _training_job_accessible(job_id, None, actor=None)
    assert "error" in _get_training_status(job_id, None, actor="bob", is_admin=False)
    assert _stop_training(job_id, None, actor="alice", is_admin=False)["status"] == "stopping"
    if job._thread is not None:
        job._thread.join(timeout=time_limit(300))


def test_proxy_only_and_completed_managed_jobs_enforce_owner_boundaries(tmp_path: Path) -> None:
    """Proxy-only foreign jobs are denied across stop, status, and stream with a manager."""
    from sc_neurocore.studio._training_control import _training_job_accessible

    manager = StudioJobManager(
        root=tmp_path / "jobs",
        allowed_kinds=frozenset({"training"}),
        default_timeout_seconds=time_limit(120),
    )
    try:
        proxy = TrainingJob(
            {"epochs": 1, "dataset": "synthetic"},
            job_id="sj_proxy_only_alice_01",
        )
        proxy.owner = "alice"
        proxy.status = "running"
        _register_job(proxy)

        assert not _training_job_accessible(proxy.id, manager, actor="bob")
        assert _training_job_accessible(proxy.id, manager, actor="alice")
        assert "error" in _stop_training(proxy.id, manager, actor="bob", is_admin=False)
        assert not proxy._stop_requested()
        assert "error" in _get_training_status(proxy.id, manager, actor="bob", is_admin=False)
        assert (
            _get_training_status(proxy.id, manager, actor="alice", is_admin=False)["job_id"]
            == proxy.id
        )
        bob_stream = [
            _decode_sse(frame)
            for frame in _stream_metrics(proxy.id, manager, actor="bob", is_admin=False)
        ]
        assert bob_stream == [{"event": "error", "data": {"message": "Job not found"}}]
        assert _stop_training(proxy.id, manager, actor="alice", is_admin=False) == {
            "job_id": proxy.id,
            "status": "stopping",
        }
        assert proxy._stop_requested()

        done = manager.submit(
            kind="training",
            owner="alice",
            request_id="req-alice-stop-done",
            task=lambda _ctx: {"final_metrics": {"val_accuracy": 0.91}},
        )
        assert manager.wait(done.job_id, timeout_seconds=time_limit(300)).status == "completed"
        assert _stop_training(done.job_id, manager, actor="alice", is_admin=False) == {
            "job_id": done.job_id,
            "status": "completed",
        }
    finally:
        manager._ledger.close()


def test_subscriber_queue_heartbeat_terminal_and_hub_bounds() -> None:
    """Cover subscriber heartbeat/terminal timeouts, bounded queue drop, and terminal replay."""
    from sc_neurocore.studio._training_events import _enqueue_bounded, _TrainingEventHub

    # Bounded queue drop on overflow and terminal-history single-replay semantics
    bounded: queue.Queue[dict[str, object]] = queue.Queue(maxsize=2)
    _enqueue_bounded(bounded, {"event": "epoch", "n": 1})
    _enqueue_bounded(bounded, {"event": "epoch", "n": 2})
    _enqueue_bounded(bounded, {"event": "epoch", "n": 3})
    assert [bounded.get_nowait()["n"], bounded.get_nowait()["n"]] == [2, 3]

    hub = _TrainingEventHub()
    legacy: queue.Queue[dict[str, object]] = queue.Queue(maxsize=10)
    hub.publish(legacy, {"event": "epoch", "data": {"epoch": 0}})
    with hub.subscribe("completed") as first:
        assert first.get_nowait()["event"] == "epoch"
    with hub.subscribe("completed") as second:
        assert second.empty()

    # Platform and proxy terminal event codecs
    assert _event_from_platform_record("failed", None, None)["event"] == "error"
    assert _event_from_platform_record("cancelled", None, None)["event"] == "stopped"
    done_proxy = TrainingJob({"epochs": 1, "dataset": "synthetic"}, job_id="sj_proxy_done_01")
    done_proxy.status = "completed"
    done_proxy.final_metrics = {"val_accuracy": 0.88}
    proxy_ev = _event_from_proxy(done_proxy)
    assert proxy_ev["event"] == "completed" and proxy_ev["data"] == {"val_accuracy": 0.88}

    # Real subscriber timeout heartbeat followed by clean terminal exit
    live = TrainingJob({"epochs": 1, "dataset": "synthetic"}, job_id="sj_heartbeat_term_01")
    live.owner = "alice"
    live.status = "running"
    _register_job(live)
    gen = cast(
        Generator[str, None, None], _stream_metrics(live.id, None, actor="alice", is_admin=False)
    )
    try:
        heartbeat = _decode_sse(next(gen))
        assert heartbeat == {"event": "heartbeat"}
        live.status = "completed"
        assert list(gen) == []
    finally:
        gen.close()
