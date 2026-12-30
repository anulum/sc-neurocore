# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — storage record wire contracts

"""Check storage record requests and responses against a live job ledger."""

import json
import os
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from sc_neurocore.studio.platform.jobs_ledger import StudioJobLedger
from sc_neurocore.studio.platform.jobs_snapshot import decode_job_snapshot
from sc_neurocore.studio.platform.policy_audit import JsonlAuditSink
from sc_neurocore.studio.platform.policy_gateway import PolicyGateway
from sc_neurocore.studio.platform.policy_models import AuditSink, AuditSinkError, InMemoryAuditSink
from sc_neurocore.studio.platform.storage_peer import read_verified_frame, write_verified_frame
from sc_neurocore.studio.platform.storage_record import serve_record_read
from sc_neurocore.studio.platform.storage_record_protocol import decode_record_request
from sc_neurocore.studio.training_contract import resolve_training_config
from tests.studio_storage_launcher_support import short_root
from tools.host_limits import time_limit


def _request() -> dict[str, object]:
    return {
        "schema_version": "studio.storage.record.v3",
        "operation": "record",
        "request_id": "trace",
        "job_id": "sj_0000000000000001",
        "workspace": "default",
        "requester": {"principal_id": "operátor", "roles": ["studio.admin"]},
    }


def test_complete_request_roundtrip_and_nullable_claim() -> None:
    """JSON reconstruction preserves version, operation, trace and requester."""
    payload = _request()
    request = decode_record_request(json.dumps(payload).encode())
    assert request.model_dump(mode="json") == payload
    assert request.requester is not None
    assert request.requester.roles == ("studio.admin",)
    payload["requester"] = None
    payload["request_id"] = None
    assert decode_record_request(json.dumps(payload).encode()).model_dump(mode="json") == payload


@pytest.mark.parametrize("field", list(_request()))
def test_every_request_field_is_required(field: str) -> None:
    """Nullable fields are explicit, not repaired with implicit defaults."""
    payload = _request()
    del payload[field]
    with pytest.raises(ValueError):
        decode_record_request(json.dumps(payload).encode())


@pytest.mark.parametrize(
    "field,value",
    [
        ("schema_version", "studio.storage.record.v1"),
        ("operation", "delete"),
        ("request_id", 1),
        ("job_id", ""),
        ("job_id", True),
        ("workspace", ""),
        ("workspace", []),
        ("sql", "SELECT * FROM jobs"),
        ("requester", {}),
        ("requester", {"principal_id": "", "roles": []}),
        ("requester", {"principal_id": "a", "roles": "studio.admin"}),
        ("requester", {"principal_id": "a", "roles": [1]}),
        ("requester", {"principal_id": "a", "roles": [""]}),
        ("requester", {"principal_id": "a", "roles": [], "trusted": True}),
    ],
)
def test_invalid_wire_contract_refuses(field: str, value: object) -> None:
    """Unknown operations, fields, coercions and malformed principal claims refuse."""
    payload = _request()
    payload[field] = value
    with pytest.raises(ValueError):
        decode_record_request(json.dumps(payload).encode())


@pytest.mark.parametrize(
    "payload",
    [
        b"[]",
        b"null",
        b"{}{}",
        b"\xff",
        b'{"operation":"record","operation":"delete"}',
        b'{"requester":{"roles":[],"roles":["studio.admin"]}}',
        b'{"request_id":NaN}',
        b'{"request_id":Infinity}',
        b"[" * 2000 + b"]" * 2000,
    ],
)
def test_ambiguous_encoding_and_nesting_refuse(payload: bytes) -> None:
    """Duplicate keys at any nesting level and invalid JSON never reach policy."""
    with pytest.raises(ValueError):
        decode_record_request(payload)


@pytest.fixture
def ledger(tmp_path: Path) -> Iterator[StudioJobLedger]:
    """Retain a real ledger and prove every read leaves job custody unchanged."""
    store = StudioJobLedger(root=tmp_path)
    store.create(
        job_id="sj_0000000000000001",
        kind="analysis",
        actor="studio-service",
        workspace="default",
        request_id="original",
        idempotency_key=None,
        experiment_sha256=None,
        admission=None,
        execution_model="process",
    )
    before = store.record("sj_0000000000000001")
    history = store.transitions(before.job_id)
    try:
        yield store
        assert store.record(before.job_id) == before
        assert store.transitions(before.job_id) == history
    finally:
        store.close()


def _exchange(
    ledger: StudioJobLedger, payload: dict[str, object], sink: AuditSink
) -> tuple[bytes | None, list[Exception]]:
    """Send one request over a socket pair to the storage service.

    Parameters
    ----------
    ledger : StudioJobLedger
        Open ledger for the job named by the caller.
    payload : dict[str, object]
        Request to send as a JSON frame.
    sink : AuditSink
        Destination for the policy decision.

    Returns
    -------
    tuple[bytes | None, list[Exception]]
        Reply bytes or end of stream, with any failures from the service thread.
    """
    left, right = socket.socketpair()
    errors: list[Exception] = []

    def serve() -> None:
        """Run the reader on its own connection and preserve its failure for the caller."""
        try:
            serve_record_read(
                left,
                ledger=ledger,
                gateway=PolicyGateway(sink),
                workspace="default",
                expected_api_uid=os.getuid(),
                max_bytes=8192,
                deadline=time.monotonic() + time_limit(300),
            )
        except Exception as exc:
            errors.append(exc)
        finally:
            ledger.close()

    with left, right:
        worker = threading.Thread(target=serve)
        worker.start()
        try:
            deadline = time.monotonic() + time_limit(300)
            write_verified_frame(
                right,
                json.dumps(payload).encode(),
                expected_uid=os.getuid(),
                max_bytes=8192,
                deadline=deadline,
            )
            try:
                result = read_verified_frame(
                    right, expected_uid=os.getuid(), max_bytes=8192, deadline=deadline
                )
            except EOFError:
                result = None
        finally:
            worker.join(timeout=time_limit(300))
            assert not worker.is_alive()
    return result, errors


@pytest.mark.parametrize("principal", [None, {"principal_id": "viewer", "roles": []}])
def test_policy_denial_returns_no_record(ledger: StudioJobLedger, principal: object) -> None:
    """Anonymous and non-admin delegation fail through the existing gateway."""
    payload = _request()
    payload["requester"] = principal
    sink = InMemoryAuditSink()
    response, errors = _exchange(ledger, payload, sink)
    assert errors == []
    assert response is not None
    assert json.loads(response) == {
        "schema_version": "studio.storage.record.v3",
        "request_id": "trace",
        "status": "forbidden",
        "record": None,
    }
    assert len(sink.events) == 1
    assert sink.events[0].decision == "deny"


def test_admin_reads_other_service_owner_without_changing_custody(ledger: StudioJobLedger) -> None:
    """Admin-global owner semantics survive real framed ledger lookup."""
    sink = InMemoryAuditSink()
    response, errors = _exchange(ledger, _request(), sink)
    assert errors == []
    assert response is not None
    envelope = json.loads(response)
    assert envelope["status"] == "ok"
    assert envelope["request_id"] == "trace"
    record = decode_job_snapshot(envelope["record"])
    assert record == ledger.record("sj_0000000000000001")
    assert record.owner == "studio-service"
    assert record.request_id == "original"
    assert sink.events[0].principal_id == "operátor"
    assert sink.events[0].request_id == "trace"
    assert sink.events[0].decision == "allow"


def test_training_record_read_preserves_config_snapshot(ledger: StudioJobLedger) -> None:
    """The real peer-verified record response retains the v7 training snapshot."""
    config = resolve_training_config({"epochs": 1, "hidden": [4]}).to_public_dict()
    job_id = "sj_0000000000000002"
    ledger.create(
        job_id=job_id,
        kind="training",
        actor="studio-training",
        workspace="default",
        request_id=None,
        idempotency_key=None,
        experiment_sha256=None,
        admission=None,
        execution_model="process",
        training_config=config,
    )
    request = _request()
    request["job_id"] = job_id

    response, errors = _exchange(ledger, request, InMemoryAuditSink())

    assert errors == []
    assert response is not None
    record = decode_job_snapshot(json.loads(response)["record"])
    assert record.job_id == job_id
    assert record.training_config == config


def test_missing_record_has_typed_outcome(ledger: StudioJobLedger) -> None:
    """Missing scoped records expose no internal exception or local path."""
    payload = _request()
    payload["job_id"] = "missing"
    response, errors = _exchange(ledger, payload, InMemoryAuditSink())
    assert errors == []
    assert response is not None
    envelope = json.loads(response)
    assert envelope["status"] == "not_found"
    assert envelope["record"] is None


def test_request_cannot_select_another_workspace(ledger: StudioJobLedger) -> None:
    """Workspace mismatch closes before policy can log a misleading allow."""
    payload = _request()
    payload["workspace"] = "another"
    sink = InMemoryAuditSink()
    response, errors = _exchange(ledger, payload, sink)
    assert response is None
    assert len(errors) == 1
    assert isinstance(errors[0], ValueError)
    assert sink.events == ()


def test_invalid_server_configuration_refuses_before_wire(ledger: StudioJobLedger) -> None:
    """Empty server workspace never waits for a peer message or accesses a job."""
    left, right = socket.socketpair()
    with left, right:
        with pytest.raises(ValueError, match="workspace"):
            serve_record_read(
                left,
                ledger=ledger,
                gateway=PolicyGateway(InMemoryAuditSink()),
                workspace="",
                expected_api_uid=os.getuid(),
                max_bytes=8192,
                deadline=time.monotonic() + time_limit(300),
            )
        assert right.recv(1) == b""


def test_exited_api_peer_cannot_reach_policy_or_ledger(ledger: StudioJobLedger) -> None:
    """The service refuses a dead connected peer before record dispatch.

    Parameters
    ----------
    ledger : StudioJobLedger
        An open job ledger whose record and transition history must stay unchanged.
    """
    # Keep the job database in its test directory. Only the socket needs a
    # short path, even when the work tree and pytest roots have long names.
    root = short_root(
        base_name="/scr" + "0" * 8,
        longest_suffix="/record.sock",
        purpose="the record reader's socket",
    )
    sink = InMemoryAuditSink()
    with (
        TemporaryDirectory(prefix="scr", dir=root) as directory,
        socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener,
    ):
        endpoint = Path(directory) / "record.sock"
        listener.bind(str(endpoint))
        listener.listen(1)
        listener.settimeout(time_limit(300))
        # A completed connect waits in the listen queue. Reap its caller
        # before taking that connection so no sleep decides the peer's state.
        child = subprocess.run(
            [
                sys.executable,
                "-c",
                "import socket,sys\nwith socket.socket(socket.AF_UNIX) as s: s.connect(sys.argv[1])",
                str(endpoint),
            ],
            capture_output=True,
            text=True,
            timeout=time_limit(300),
            check=False,
        )
        assert child.returncode == 0, child.stderr
        channel, _ = listener.accept()
        with channel:
            with pytest.raises(PermissionError):
                serve_record_read(
                    channel,
                    ledger=ledger,
                    gateway=PolicyGateway(sink),
                    workspace="default",
                    expected_api_uid=os.getuid(),
                    max_bytes=8192,
                    deadline=time.monotonic() + time_limit(300),
                )
            assert channel.fileno() == -1
            assert sink.events == ()


def test_audit_failure_sends_no_record(ledger: StudioJobLedger, tmp_path: Path) -> None:
    """Withhold a record until the persistent sink can log the request.

    Parameters
    ----------
    ledger : StudioJobLedger
        The record visible to the requesting administrator.
    tmp_path : Path
        Private location for the audit log and the file blocking its parent.
    """
    parent = tmp_path / "record-audit"
    parent.write_bytes(b"existing file")
    log = parent / "events.jsonl"
    sink = JsonlAuditSink(log)
    response, errors = _exchange(ledger, _request(), sink)
    assert response is None
    assert len(errors) == 1
    assert isinstance(errors[0], AuditSinkError)
    assert parent.read_bytes() == b"existing file"
    assert sink.status().last_error == "AuditParentIsNotDirectory"

    parent.rename(tmp_path / "preserved-file")
    retried, errors = _exchange(ledger, _request(), sink)
    assert errors == []
    assert retried is not None
    envelope = json.loads(retried)
    assert envelope["status"] == "ok"
    assert decode_job_snapshot(envelope["record"]) == ledger.record("sj_0000000000000001")
    row = json.loads(log.read_bytes())
    assert row["decision"] == "allow"
    assert row["request_id"] == envelope["request_id"] == "trace"
    status = sink.status()
    assert status.healthy and status.integrity_verified
    assert status.retained_event_count == 1
    assert status.latest_event_hash == row["event_hash"]


@pytest.mark.parametrize(
    "field,value",
    [("operation", "delete"), ("schema_version", "v99"), ("sql", "SELECT * FROM jobs")],
)
def test_malformed_operation_closes_before_policy(
    ledger: StudioJobLedger, field: str, value: object
) -> None:
    """Actual framed invalid requests never reach policy or record lookup."""
    payload = _request()
    payload[field] = value
    sink = InMemoryAuditSink()
    response, errors = _exchange(ledger, payload, sink)
    assert response is None
    assert len(errors) == 1
    assert isinstance(errors[0], ValueError)
    assert sink.events == ()


def test_laboratory_route_hides_another_owners_record(ledger: StudioJobLedger) -> None:
    """A fits-route read of a record the requester does not own reports it as absent."""
    payload = _request()
    payload["authorized_route"] = "/api/fits/jobs/{job_id}"
    response, errors = _exchange(ledger, payload, InMemoryAuditSink())
    assert errors == []
    assert response is not None
    envelope = json.loads(response)
    assert envelope["status"] == "not_found" and envelope["record"] is None


def test_laboratory_route_returns_the_requesters_own_fit(ledger: StudioJobLedger) -> None:
    """The owner of a fit job reads it through the fits route."""
    job_id = "sj_0000000000000003"
    ledger.create(
        job_id=job_id,
        kind="analysis",
        actor="operátor",
        workspace="default",
        request_id=None,
        idempotency_key=None,
        experiment_sha256=None,
        admission={"laboratory_task": "fit"},
        execution_model="process",
    )
    payload = _request()
    payload["job_id"] = job_id
    payload["authorized_route"] = "/api/fits/jobs/{job_id}"
    response, errors = _exchange(ledger, payload, InMemoryAuditSink())
    assert errors == []
    assert response is not None
    envelope = json.loads(response)
    assert envelope["status"] == "ok"
    assert decode_job_snapshot(envelope["record"]).job_id == job_id
