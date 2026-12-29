# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Hosted job responsiveness under real ledger contention

"""Exercise public Studio routes while a ledger writer or reservation is active."""

from __future__ import annotations

import hashlib
import sqlite3
import time
from collections.abc import Awaitable, Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from queue import Queue

import pytest
from anyio import to_thread, wait_all_tasks_blocked
from fastapi import Request
from starlette.responses import Response
from starlette.testclient import TestClient

from sc_neurocore.studio.app import create_app
from sc_neurocore.studio.platform import StudioRuntimeSettings
from sc_neurocore.studio.platform.jobs_admission import (
    DEFAULT_MAX_CONCURRENT_JOBS,
    DEFAULT_MAX_QUEUED_JOBS,
)
from sc_neurocore.studio.platform.jobs_ledger import StudioJobLedger
from sc_neurocore.studio.platform.jobs_ledger_schema import LEDGER_FILENAME
from sc_neurocore.studio.platform.jobs_shared_admission import SharedJobAdmission
from tests.test_studio_host_jobs import completed
from tools.host_limits import time_limit


@pytest.fixture
def client(tmp_path: Path) -> Iterator[TestClient]:
    """Serve the Studio application with test-owned persistent job storage."""
    settings = StudioRuntimeSettings(job_root_path=str(tmp_path))
    with TestClient(
        create_app(settings),
        base_url="http://127.0.0.1:8001",
        headers={"Origin": "http://127.0.0.1:5173"},
    ) as connection:
        yield connection


def test_status_reads_a_committed_snapshot_during_a_writer(
    client: TestClient, tmp_path: Path
) -> None:
    """Job status remains available while another participant holds the writer lock."""
    endpoint = "/api/studio/jobs/status"
    baseline = client.get(endpoint)
    assert baseline.status_code == 200
    with (
        closing(sqlite3.connect(tmp_path / LEDGER_FILENAME, isolation_level=None)) as writer,
        ThreadPoolExecutor(max_workers=1) as caller,
    ):
        assert writer.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
        writer.execute("BEGIN IMMEDIATE")
        try:
            observed = caller.submit(client.get, endpoint).result(timeout=time_limit(300))
            assert writer.in_transaction
            assert observed.status_code == 200
            assert observed.json()["admission"] == baseline.json()["admission"]
        finally:
            writer.rollback()


def test_queued_host_submission_shares_api_and_recovers_capacity(
    client: TestClient, tmp_path: Path
) -> None:
    """Keep operator reads live while a hosted job waits, then run and seal that job."""
    peer = StudioJobLedger(root=tmp_path)
    admission = SharedJobAdmission(
        peer, max_concurrent=DEFAULT_MAX_CONCURRENT_JOBS, max_queued=DEFAULT_MAX_QUEUED_JOBS
    )
    held: list[str] = []
    try:
        for index in range(DEFAULT_MAX_CONCURRENT_JOBS):
            job_id = f"sj_{index:016x}"
            admission.admit(
                job_id=job_id,
                kind="analysis",
                actor="capacity-peer",
                workspace="default",
                request_id=None,
                idempotency_key=None,
                experiment_sha256=None,
                admission=None,
                execution_model="process",
            )
            held.append(job_id)
        with ThreadPoolExecutor(max_workers=2) as callers:
            pending = callers.submit(
                client.post,
                "/api/studio/host-jobs",
                json={
                    "operation": "simulate",
                    "request": {
                        "equations": ["dv/dt = I"],
                        "init": {"v": 0},
                        "current": 2,
                        "duration": 1,
                        "dt": 0.25,
                    },
                },
            )
            try:
                deadline = time.monotonic() + time_limit(300)
                while admission.snapshot().queued != 1:
                    assert time.monotonic() < deadline, "Hosted worker did not reach the queue"
                    time.sleep(0.01)
                health = callers.submit(client.get, "/api/health").result(timeout=time_limit(300))
                assert health.status_code == 200
                status = callers.submit(client.get, "/api/studio/jobs/status").result(
                    timeout=time_limit(300)
                )
                assert status.status_code == 200
                assert status.json()["admission"]["running"] == DEFAULT_MAX_CONCURRENT_JOBS
                assert status.json()["admission"]["queued"] == 1
                assert not pending.done()
            finally:
                for job_id in held:
                    peer.transition(job_id, "interrupted")
                    admission.release(job_id=job_id)
            response = pending.result(timeout=time_limit(300))
        assert response.status_code == 200, response.text
        job_id = response.json()["job_id"]
        record = completed(client, job_id)
        download = client.get(f"/api/studio/jobs/{job_id}/artifacts/host/result.json")
        assert download.status_code == 200
        assert download.json()["states"]["v"] == [0.5, 1, 1.5, 2]
        assert download.json() == record["result"]
        artifacts = record["artifacts"]
        assert isinstance(artifacts, list)
        artifact = next(
            item
            for item in artifacts
            if isinstance(item, dict) and item["relative_path"] == "host/result.json"
        )
        assert hashlib.sha256(download.content).hexdigest() == artifact["sha256"]
        deadline = time.monotonic() + time_limit(300)
        while True:
            response = client.get("/api/studio/jobs/status")
            assert response.status_code == 200
            counters = response.json()["admission"]
            if counters["queued"] == 0 and counters["running"] == 0:
                assert counters["admitted"] == DEFAULT_MAX_CONCURRENT_JOBS + 1
                break
            assert time.monotonic() < deadline, "Completed hosted job did not release capacity"
            time.sleep(0.025)
    finally:
        peer.close()


def test_hosted_writers_keep_a_thread_available_for_job_controls(tmp_path: Path) -> None:
    """With one control thread, inspect jobs while two real writes wait for SQLite."""
    app = create_app(StudioRuntimeSettings(job_root_path=str(tmp_path)))
    received: Queue[None] = Queue()

    @app.middleware("http")
    async def track_hosted_body(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        """Observe when both hosted requests have delivered their actual HTTP bodies."""
        if request.method == "POST" and request.url.path == "/api/studio/host-jobs":
            await request.body()
            received.put(None)
        return await call_next(request)

    def limit_control_workers() -> None:
        """Give the normal API thread pool one token to model a constrained host."""
        to_thread.current_default_thread_limiter().total_tokens = 1

    with (
        TestClient(
            app,
            base_url="http://127.0.0.1:8001",
            headers={"Origin": "http://127.0.0.1:5173"},
        ) as client,
        closing(sqlite3.connect(tmp_path / LEDGER_FILENAME, isolation_level=None)) as writer,
        ThreadPoolExecutor(max_workers=3) as callers,
    ):
        portal = client.portal
        assert portal is not None
        portal.call(limit_control_workers)
        writer.execute("BEGIN IMMEDIATE")
        try:
            responses = [
                callers.submit(
                    client.post,
                    "/api/studio/host-jobs",
                    json={
                        "operation": "simulate",
                        "request": {"equations": ["dv/dt = I"], "current": current, "duration": 1},
                    },
                )
                for current in (1, 2)
            ]
            for _ in responses:
                received.get(timeout=time_limit(300))
            portal.call(wait_all_tasks_blocked)
            assert not any(response.done() for response in responses)
            status = callers.submit(client.get, "/api/studio/jobs/status").result(
                timeout=time_limit(300)
            )
            assert status.status_code == 200
            assert status.json()["admission"]["admitted"] == 0
            missing = callers.submit(
                client.post, "/api/studio/jobs/sj_ffffffffffffffff/cancel"
            ).result(timeout=time_limit(300))
            assert missing.status_code == 404
            assert missing.json() == {"detail": "job_not_found"}
            assert writer.in_transaction
        finally:
            writer.rollback()
        admitted = [response.result(timeout=time_limit(300)) for response in responses]
        assert all(response.status_code == 200 for response in admitted)
        job_ids = {response.json()["job_id"] for response in admitted}
        assert len(job_ids) == 2
        assert all(completed(client, job_id)["status"] == "completed" for job_id in job_ids)
