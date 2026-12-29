# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio owner-scoped analysis and model-scan job route tests

"""Verify non-admin authenticated job polling, cancellation, and cross-user isolation.

Tests drive the real FastAPI Studio application, real policy gateway, real process
job workers, and the storage authority's handlers over a real SQLite ledger.
"""

from __future__ import annotations

import hashlib
import json
import os
import socket
import time
from pathlib import Path
from typing import Any

import pytest
from starlette.testclient import TestClient

from sc_neurocore.studio.app import create_app
from sc_neurocore.studio.platform import StudioRuntimeSettings
from sc_neurocore.studio.platform.jobs_ledger import StudioJobLedger
from sc_neurocore.studio.platform.policy_gateway import PolicyGateway
from sc_neurocore.studio.platform.policy_models import InMemoryAuditSink, RouteVisibility
from sc_neurocore.studio.platform.policy_routes import build_default_studio_route_policy_registry
from sc_neurocore.studio.platform.storage_cancel import apply_cancel
from sc_neurocore.studio.platform.storage_cancel_protocol import (
    CANCEL_SCHEMA_VERSION,
    StorageCancelRequest,
)
from sc_neurocore.studio.platform.storage_record import serve_record_read
from sc_neurocore.studio.platform.storage_record_protocol import (
    StorageRecordRequest,
    StorageRequester,
    decode_record_response,
)
from sc_neurocore.studio.platform.storage_view_content import read_view_content
from tools.host_limits import time_limit

ANALYSIS_REQUEST: dict[str, Any] = {
    "analysis": "bifurcation",
    "payload": {
        "equations": ["dv/dt = (-v + I)/tau_m"],
        "params": {"tau_m": 10.0},
        "init": {"v": 0.0},
        "sweep_param": "tau_m",
        "sweep_min": 5.0,
        "sweep_max": 15.0,
        "sweep_steps": 5,
        "duration": 20.0,
        "dt": 0.5,
        "current": 10.0,
    },
}


def _policy_client(tmp_path: Path) -> TestClient:
    """Build a policy-enforced Studio client with two non-admin principals and an admin."""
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
    identities.chmod(0o600)
    settings = StudioRuntimeSettings(
        job_root_path=str(tmp_path / "jobs"),
        enforce_route_policies=True,
        identity_file_path=str(identities),
        allow_header_principal=False,
    )
    return TestClient(
        create_app(settings),
        base_url="http://127.0.0.1",
        headers={"sec-fetch-site": "none"},
    )


def _auth(token: str) -> dict[str, str]:
    """Return bearer authentication headers."""
    return {"authorization": f"Bearer {token}"}


def _poll_until_completed(
    client: TestClient,
    route: str,
    headers: dict[str, str],
) -> dict[str, Any]:
    """Poll a job status route until completed."""
    deadline = time.monotonic() + time_limit(90)
    last: dict[str, Any] = {}
    while time.monotonic() < deadline:
        resp = client.get(route, headers=headers)
        assert resp.status_code == 200, resp.text
        last = resp.json()
        if last.get("status") == "completed":
            record: dict[str, Any] = last
            return record
        if last.get("status") in {"failed", "timed_out", "cancelled"}:
            pytest.fail(f"unexpected terminal status: {last}")
        time.sleep(0.05)
    pytest.fail(f"the job did not complete within its limit: {last}")


def test_owner_scoped_analysis_and_model_scan_routes_registered_as_authenticated() -> None:
    """Analysis and model-scan status/cancel routes are AUTHENTICATED, while /api/studio/jobs stays ADMIN."""
    registry = build_default_studio_route_policy_registry()
    for method, route in [
        ("GET", "/api/analysis/jobs/{job_id}"),
        ("POST", "/api/analysis/jobs/{job_id}/cancel"),
        ("GET", "/api/models/scan/jobs/{job_id}"),
        ("POST", "/api/models/scan/jobs/{job_id}/cancel"),
    ]:
        policy = registry.policy_for(method, route)
        assert policy.visibility is RouteVisibility.AUTHENTICATED
    assert (
        registry.policy_for("GET", "/api/studio/jobs/{job_id}").visibility is RouteVisibility.ADMIN
    )


def test_non_admin_analysis_job_submit_poll_cancel_and_cross_user_isolation(tmp_path: Path) -> None:
    """Non-admin principal can submit, poll, and cancel own analysis jobs while other viewers get 404."""
    with _policy_client(tmp_path) as client:
        submitted = client.post(
            "/api/analysis/jobs",
            json=ANALYSIS_REQUEST,
            headers=_auth("alice-secret"),
        )
        assert submitted.status_code == 200, submitted.text
        receipt = submitted.json()
        job_id = receipt["job_id"]
        status_route = receipt["status_route"]
        assert status_route == f"/api/analysis/jobs/{job_id}"
        assert receipt["job"]["owner"] == "alice"

        # Alice polls her own status_route to completion (never hitting ADMIN-only /api/studio/jobs)
        completed = _poll_until_completed(client, status_route, _auth("alice-secret"))
        assert completed["owner"] == "alice"
        assert completed["kind"] == "analysis"
        assert completed["result"]["param_name"] == "tau_m"

        # Alice can call her own cancel route (idempotent on completed job)
        cancelled = client.post(
            f"/api/analysis/jobs/{job_id}/cancel", headers=_auth("alice-secret")
        )
        assert cancelled.status_code == 200
        assert cancelled.json()["job_id"] == job_id

        # Bob cannot read or cancel Alice's analysis job
        assert client.get(status_route, headers=_auth("bob-secret")).status_code == 404
        assert (
            client.post(
                f"/api/analysis/jobs/{job_id}/cancel", headers=_auth("bob-secret")
            ).status_code
            == 404
        )
        # Invalid job IDs and cross-family routes return 404
        assert (
            client.get("/api/analysis/jobs/not-a-job-id", headers=_auth("alice-secret")).status_code
            == 404
        )
        assert (
            client.get(f"/api/models/scan/jobs/{job_id}", headers=_auth("alice-secret")).status_code
            == 404
        )
        assert (
            client.post(
                f"/api/models/scan/jobs/{job_id}/cancel", headers=_auth("alice-secret")
            ).status_code
            == 404
        )

        # Admin-only route remains blocked for Alice and accessible for admin-op
        assert (
            client.get(f"/api/studio/jobs/{job_id}", headers=_auth("alice-secret")).status_code
            == 403
        )
        admin_view = client.get(f"/api/studio/jobs/{job_id}", headers=_auth("admin-secret"))
        assert admin_view.status_code == 200
        assert admin_view.json()["owner"] == "alice"


def test_non_admin_model_scan_job_submit_poll_cancel_and_cross_user_isolation(
    tmp_path: Path,
) -> None:
    """Non-admin principal can submit, poll, and cancel own model-scan jobs while other viewers get 404."""
    with _policy_client(tmp_path) as client:
        submitted = client.post(
            "/api/models/scan/jobs",
            headers=_auth("alice-secret"),
        )
        assert submitted.status_code == 200, submitted.text
        receipt = submitted.json()
        job_id = receipt["job_id"]
        status_route = receipt["status_route"]
        assert status_route == f"/api/models/scan/jobs/{job_id}"
        assert receipt["job"]["owner"] == "alice"

        # Alice can immediately poll and cancel her model_scan job
        status_resp = client.get(status_route, headers=_auth("alice-secret"))
        assert status_resp.status_code == 200, status_resp.text
        assert status_resp.json()["owner"] == "alice"
        assert status_resp.json()["kind"] == "model_scan"

        cancel_resp = client.post(
            f"/api/models/scan/jobs/{job_id}/cancel", headers=_auth("alice-secret")
        )
        assert cancel_resp.status_code == 200, cancel_resp.text
        assert cancel_resp.json()["job_id"] == job_id

        # Bob cannot read or cancel Alice's model-scan job
        assert client.get(status_route, headers=_auth("bob-secret")).status_code == 404
        assert (
            client.post(
                f"/api/models/scan/jobs/{job_id}/cancel", headers=_auth("bob-secret")
            ).status_code
            == 404
        )
        # Invalid job ID and cross-family /api/analysis/jobs/{job_id} return 404
        assert (
            client.get(
                "/api/models/scan/jobs/not-a-job-id", headers=_auth("alice-secret")
            ).status_code
            == 404
        )
        assert (
            client.get(f"/api/analysis/jobs/{job_id}", headers=_auth("alice-secret")).status_code
            == 404
        )
        assert (
            client.post(
                f"/api/analysis/jobs/{job_id}/cancel", headers=_auth("alice-secret")
            ).status_code
            == 404
        )

        # Admin-only route stays 403 for Alice and 200 for admin-op
        assert (
            client.get(f"/api/studio/jobs/{job_id}", headers=_auth("alice-secret")).status_code
            == 403
        )
        admin_view = client.get(f"/api/studio/jobs/{job_id}", headers=_auth("admin-secret"))
        assert admin_view.status_code == 200
        assert admin_view.json()["owner"] == "alice"


def test_an_administrator_cancels_the_jobs_of_another_person_at_the_general_address(
    tmp_path: Path,
) -> None:
    """The role opens the general address for both families; their own addresses stay closed."""
    with _policy_client(tmp_path) as client:
        for address, body in [
            ("/api/models/scan/jobs", None),
            ("/api/analysis/jobs", ANALYSIS_REQUEST),
        ]:
            submitted = client.post(address, headers=_auth("alice-secret"), json=body)
            assert submitted.status_code == 200, submitted.text
            job_id = submitted.json()["job_id"]
            general = f"/api/studio/jobs/{job_id}/cancel"

            assert client.post(general, headers=_auth("bob-secret")).status_code == 403
            own = client.post(f"{address}/{job_id}/cancel", headers=_auth("admin-secret"))
            assert own.status_code == 404
            ended = client.post(general, headers=_auth("admin-secret"))
            assert (ended.status_code, ended.json()["owner"]) == (200, "alice")


def _roundtrip_storage_record(
    ledger: StudioJobLedger,
    gateway: PolicyGateway,
    request: StorageRecordRequest,
) -> dict[str, Any]:
    """Run one real peer-verified serve_record_read exchange over Unix socketpair."""
    server_sock, client_sock = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    uid = os.getuid()
    deadline = time.monotonic() + time_limit(30)
    frame = request.model_dump_json().encode("utf-8")
    try:
        client_sock.sendall(len(frame).to_bytes(4, "big") + frame)
        serve_record_read(
            server_sock,
            ledger=ledger,
            gateway=gateway,
            workspace="default",
            expected_api_uid=uid,
            max_bytes=1 << 20,
            deadline=deadline,
        )
        raw = read_view_content(
            client_sock,
            expected_uid=uid,
            frame_max_bytes=1 << 20,
            content_schema="studio.storage.record.v3",
            request_id=request.request_id,
            max_content_bytes=1 << 20,
            deadline=deadline,
        )
        decoded: dict[str, Any] = json.loads(raw.decode("utf-8"))
        return decoded
    finally:
        client_sock.close()


def test_isolated_storage_record_and_cancel_enforce_owner_and_family_for_analysis_and_scan(
    tmp_path: Path,
) -> None:
    """Isolated storage record/cancel handlers enforce owner and job-family confinement."""
    ledger = StudioJobLedger(root=tmp_path)
    gateway = PolicyGateway(audit_sink=InMemoryAuditSink())
    alice = StorageRequester(principal_id="alice", roles=("studio.viewer",))
    bob = StorageRequester(principal_id="bob", roles=("studio.viewer",))
    try:
        analysis_rec = ledger.create(
            job_id="sj_00000000000000a1",
            kind="analysis",
            actor="alice",
            workspace="default",
            request_id=None,
            idempotency_key=None,
            experiment_sha256=None,
            admission={"analysis_task": "bifurcation"},
            execution_model="process",
        ).record
        scan_rec = ledger.create(
            job_id="sj_00000000000000b2",
            kind="model_scan",
            actor="alice",
            workspace="default",
            request_id=None,
            idempotency_key=None,
            experiment_sha256=None,
            admission={},
            execution_model="process",
        ).record

        # Analysis record read: Alice ok, Bob not_found, wrong route not_found
        req_ok = StorageRecordRequest(
            schema_version="studio.storage.record.v3",
            operation="record",
            request_id="req-1",
            job_id=analysis_rec.job_id,
            workspace="default",
            requester=alice,
            authorized_route="/api/analysis/jobs/{job_id}",
        )
        ok_payload = _roundtrip_storage_record(ledger, gateway, req_ok)
        assert ok_payload["status"] == "ok"
        assert (
            decode_record_response(json.dumps(ok_payload).encode(), request=req_ok).owner == "alice"
        )

        bob_payload = _roundtrip_storage_record(
            ledger,
            gateway,
            req_ok.model_copy(update={"requester": bob}),
        )
        assert bob_payload["status"] == "not_found"

        wrong_family = _roundtrip_storage_record(
            ledger,
            gateway,
            req_ok.model_copy(update={"authorized_route": "/api/models/scan/jobs/{job_id}"}),
        )
        assert wrong_family["status"] == "not_found"

        # Model scan record read: Alice ok, Bob not_found, wrong route not_found
        scan_req = StorageRecordRequest(
            schema_version="studio.storage.record.v3",
            operation="record",
            request_id="req-2",
            job_id=scan_rec.job_id,
            workspace="default",
            requester=alice,
            authorized_route="/api/models/scan/jobs/{job_id}",
        )
        assert _roundtrip_storage_record(ledger, gateway, scan_req)["status"] == "ok"
        assert (
            _roundtrip_storage_record(
                ledger, gateway, scan_req.model_copy(update={"requester": bob})
            )["status"]
            == "not_found"
        )
        assert (
            _roundtrip_storage_record(
                ledger,
                gateway,
                scan_req.model_copy(update={"authorized_route": "/api/analysis/jobs/{job_id}"}),
            )["status"]
            == "not_found"
        )

        # Cancel checks via apply_cancel
        analysis_cancel = StorageCancelRequest(
            schema_version=CANCEL_SCHEMA_VERSION,
            operation="cancel",
            request_id="0" * 32,
            workspace="default",
            requester=bob,
            job_id=analysis_rec.job_id,
            authorized_route="/api/analysis/jobs/{job_id}/cancel",
        )
        assert apply_cancel(ledger, analysis_cancel, allowed=True).status == "not_found"
        assert (
            apply_cancel(
                ledger,
                analysis_cancel.model_copy(
                    update={
                        "requester": alice,
                        "authorized_route": "/api/models/scan/jobs/{job_id}/cancel",
                    }
                ),
                allowed=True,
            ).status
            == "not_found"
        )
        assert (
            apply_cancel(
                ledger, analysis_cancel.model_copy(update={"requester": alice}), allowed=True
            ).status
            == "ok"
        )

        scan_cancel = StorageCancelRequest(
            schema_version=CANCEL_SCHEMA_VERSION,
            operation="cancel",
            request_id="1" * 32,
            workspace="default",
            requester=bob,
            job_id=scan_rec.job_id,
            authorized_route="/api/models/scan/jobs/{job_id}/cancel",
        )
        assert apply_cancel(ledger, scan_cancel, allowed=True).status == "not_found"
        assert (
            apply_cancel(
                ledger,
                scan_cancel.model_copy(
                    update={
                        "requester": alice,
                        "authorized_route": "/api/analysis/jobs/{job_id}/cancel",
                    }
                ),
                allowed=True,
            ).status
            == "not_found"
        )
        assert (
            apply_cancel(
                ledger, scan_cancel.model_copy(update={"requester": alice}), allowed=True
            ).status
            == "ok"
        )
    finally:
        ledger.close()


@pytest.mark.parametrize(
    "route",
    [
        "/api/analysis/jobs/sj_0000000000000099",
        "/api/models/scan/jobs/sj_0000000000000099",
        "/api/analysis/jobs/not-a-job-id",
        "/api/models/scan/jobs/not-a-job-id",
    ],
)
def test_unknown_or_malformed_job_ids_are_not_found_for_status_and_cancel(
    tmp_path: Path, route: str
) -> None:
    """A well-formed id that names no job and a malformed id both answer 404, never 500.

    Parameters
    ----------
    tmp_path : Path
        Per-test job root.
    route : str
        The status route; its cancel route is the same path with ``/cancel``.
    """
    with _policy_client(tmp_path) as client:
        headers = _auth("alice-secret")
        assert client.get(route, headers=headers).status_code == 404
        assert client.post(route + "/cancel", headers=headers).status_code == 404
