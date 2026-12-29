# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio operator job lifecycle tests

"""Exercise the operator API, real worker and durable artifact store over HTTP."""

from __future__ import annotations

import hashlib
import json
import os
import secrets
import signal
import socket
import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import httpx
import pytest
from tools.host_limits import time_limit


@pytest.fixture
def operator_credentials(tmp_path: Path) -> tuple[httpx.Headers, httpx.Headers]:
    """Provision two ephemeral principals with the normal identity file schema."""
    accounts = []
    headers = []
    for role in ("studio.admin", "studio.viewer"):
        token = secrets.token_urlsafe(32)
        accounts.append(
            {
                "principal_id": role,
                "roles": [role],
                "token_sha256": hashlib.sha256(token.encode()).hexdigest(),
            }
        )
        headers.append(httpx.Headers({"Authorization": f"Bearer {token}"}))
    identity = tmp_path / "identity.json"
    identity.touch(mode=0o600)
    identity.write_text(
        json.dumps(
            {"schema_version": "sc-neurocore.studio.identity.v1", "service_accounts": accounts}
        ),
        encoding="utf-8",
    )
    return headers[0], headers[1]


@contextmanager
def operator_service(root: Path, log_name: str) -> Iterator[httpx.Client]:
    """Run the shipped ASGI application with a private ledger and a loopback listener."""
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith("SC_NEUROCORE_STUDIO_")
    }
    env.update(
        {
            "SC_NEUROCORE_STUDIO_DEPLOYMENT_PROFILE": "development",
            "SC_NEUROCORE_STUDIO_ENFORCE_ROUTE_POLICIES": "true",
            "SC_NEUROCORE_STUDIO_ALLOW_HEADER_PRINCIPAL": "false",
            "SC_NEUROCORE_STUDIO_IDENTITY_FILE": str(root / "identity.json"),
            "SC_NEUROCORE_STUDIO_JOB_ROOT": str(root / "jobs"),
            "SC_NEUROCORE_STUDIO_AUDIT_LOG_PATH": str(root / "audit.jsonl"),
            "XDG_CACHE_HOME": str(root / "cache"),
            "XDG_CONFIG_HOME": str(root / "config"),
            "XDG_DATA_HOME": str(root / "data"),
            "XDG_STATE_HOME": str(root / "state"),
        }
    )
    log_path = root / log_name
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        origin = f"http://127.0.0.1:{listener.getsockname()[1]}"
        env["SC_NEUROCORE_STUDIO_CORS_ORIGINS"] = origin
        env["SC_NEUROCORE_STUDIO_WEBSOCKET_ALLOWED_ORIGINS"] = origin
        descriptor = listener.fileno()
        with (
            log_path.open("wb") as log,
            subprocess.Popen(
                [
                    sys.executable,
                    "-B",
                    "-m",
                    "uvicorn",
                    "sc_neurocore.studio.app:create_app",
                    "--factory",
                    "--fd",
                    str(descriptor),
                ],
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                pass_fds=(descriptor,),
            ) as backend,
            httpx.Client(
                base_url=origin,
                headers={"Origin": origin},
                trust_env=False,
                timeout=time_limit(300),
            ) as client,
        ):
            listener.close()
            try:
                deadline = time.monotonic() + time_limit(900)
                while True:
                    assert backend.poll() is None, log_path.read_text()
                    try:
                        health = client.get("/api/health", timeout=time_limit(300))
                    except (httpx.ConnectError, httpx.ReadTimeout):
                        if time.monotonic() >= deadline:
                            raise
                        time.sleep(0.05)
                    else:
                        assert health.status_code == 200, health.text
                        break
                yield client
            finally:
                backend.send_signal(signal.SIGINT)
                try:
                    status = backend.wait(timeout=time_limit(300))
                except subprocess.TimeoutExpired:
                    backend.kill()
                    backend.wait()
                    raise
            assert status == 0, log_path.read_text()


def completed_job(client: httpx.Client, endpoint: str, admin: httpx.Headers) -> httpx.Response:
    """Read the operator job record until the real worker has published a terminal result."""
    deadline = time.monotonic() + time_limit(300)
    while time.monotonic() < deadline:
        response = client.get(endpoint, headers=admin)
        assert response.status_code == 200, response.text
        state = response.json()["status"]
        if state == "completed":
            return response
        assert state in {"pending", "running"}, response.text
        time.sleep(0.05)
    pytest.fail("The Studio worker did not publish the result before the deadline")


def test_operator_reopens_a_sealed_worker_artifact_after_service_restart(
    tmp_path: Path, operator_credentials: tuple[httpx.Headers, httpx.Headers]
) -> None:
    """Run a real analysis and preserve its record, bytes and digest across a service restart."""
    admin, viewer = operator_credentials
    with operator_service(tmp_path, "first-backend.log") as client:
        accepted = client.post(
            "/api/studio/host-jobs",
            headers=viewer,
            json={
                "operation": "simulate",
                "request": {
                    "equations": ["dv/dt = I"],
                    "current": 2.0,
                    "duration": 1.0,
                    "dt": 0.25,
                    "init": {"v": 0.0},
                },
            },
        )
        assert accepted.status_code == 200, accepted.text
        job_id = accepted.json()["job_id"]
        endpoint = f"/api/studio/jobs/{job_id}"
        finished = completed_job(client, endpoint, admin)
        record = finished.json()
        assert record["execution_model"] == "process", finished.text
        assert record["result"]["states"]["v"] == [0.5, 1.0, 1.5, 2.0]
        listed = client.get("/api/studio/jobs", headers=admin)
        assert listed.status_code == 200, listed.text
        assert [job["job_id"] for job in listed.json()["jobs"]] == [job_id]
        assert str(tmp_path) not in listed.text
        assert str(tmp_path) not in finished.text

        (artifact,) = record["artifacts"]
        assert artifact["relative_path"] == "host/result.json"
        url = endpoint + "/artifacts/host/result.json"
        assert client.get(url, headers=viewer).status_code == 403
        first = client.get(url, headers=admin)
        assert first.status_code == 200, first.text
        assert first.json() == record["result"]
        assert first.headers["content-disposition"] == 'attachment; filename="result.json"'
        assert int(first.headers["x-studio-artifact-size"]) == len(first.content)
        digest = hashlib.sha256(first.content).hexdigest()
        assert first.headers["x-studio-artifact-sha256"] == artifact["sha256"] == digest

    stored = tmp_path / "jobs" / job_id / artifact["relative_path"]
    assert stored.read_bytes() == first.content
    with operator_service(tmp_path, "reopened-backend.log") as client:
        reopened = client.get(endpoint, headers=admin)
        assert reopened.status_code == 200, reopened.text
        assert reopened.json()["status"] == "completed"
        assert reopened.json()["artifacts"] == record["artifacts"]
        downloaded = client.get(url, headers=admin)
        assert downloaded.status_code == 200, downloaded.text
        assert downloaded.content == first.content
        assert downloaded.headers["x-studio-artifact-sha256"] == digest

        # Change one byte in the isolated store while preserving the recorded size.
        stored.write_bytes(first.content[:-1] + b" ")
        try:
            refused = client.get(url, headers=admin)
            assert refused.status_code == 409, refused.text
            assert refused.json() == {"detail": "job_artifact_unavailable"}
        finally:
            stored.write_bytes(first.content)
        recovered = client.get(url, headers=admin)
        assert recovered.status_code == 200, recovered.text
        assert recovered.content == first.content


def test_operator_job_reads_refuse_invalid_requests_without_changing_state(
    tmp_path: Path, operator_credentials: tuple[httpx.Headers, httpx.Headers]
) -> None:
    """Refuse unknown jobs and an invalid purge cursor while leaving the journal unchanged."""
    admin, _ = operator_credentials
    with operator_service(tmp_path, "inspection-backend.log") as client:
        health = client.get("/api/studio/jobs/status")
        assert health.status_code == 200, health.text
        assert health.json()["pending_purge_count"] == 0
        assert client.get("/api/studio/jobs").status_code == 401

        absent = "/api/studio/jobs/sj_0000000000000000"
        for endpoint, detail in (
            (absent, "job_not_found"),
            (absent + "/artifacts/host/result.json", "job_artifact_not_found"),
        ):
            response = client.get(endpoint, headers=admin)
            assert response.status_code == 404, response.text
            assert response.json() == {"detail": detail}

        journal = "/api/studio/jobs/purges"
        before = client.get(journal, headers=admin)
        assert before.status_code == 200, before.text
        assert before.json() == {
            "schema_version": "studio.jobs.purges.v1",
            "purges": [],
            "next_after": None,
        }
        invalid = client.get(journal, headers=admin, params={"after": "not-a-job"})
        assert invalid.status_code == 422, invalid.text
        assert invalid.json() == {"detail": "invalid_purge_page"}
        after = client.get(journal, headers=admin)
        assert after.status_code == 200, after.text
        assert after.content == before.content
