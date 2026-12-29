# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — sealed artefact reads from the storage authority

"""Completed artefacts are served only from the authority's sealed, verified copy.

Artefacts are sealed by the real finish exchange of a started job whose real
worker stopped; reads go over real sockets through the service's dispatch.
Damage is done to the real sealed files.
"""

from __future__ import annotations

import os
import socket
import threading
import time
from pathlib import Path
from dataclasses import replace

import pytest

from sc_neurocore.studio.platform.jobs_ledger import StudioJobLedger
from sc_neurocore.studio.platform.jobs_models import (
    StudioJobArtifactPayload,
    StudioJobArtifactUnavailable,
)
from sc_neurocore.studio.platform.storage_artifact_client import artifact_request, exchange_artifact
from sc_neurocore.studio.platform.storage_artifact_protocol import ArtifactRoute
from sc_neurocore.studio.platform.storage_artifact_read import serve_artifact_read
from sc_neurocore.studio.platform.policy_gateway import PolicyGateway
from sc_neurocore.studio.platform.policy_models import InMemoryAuditSink
from sc_neurocore.studio.platform.storage_record_protocol import StorageRequester
from tests.studio_storage_finish_support import FILES, finish, request, started, stop
from tests.studio_storage_generation_support import FRAME, Authority
from tests.studio_storage_supervision_support import (
    JOB,
)
from tests.studio_storage_supervision_support import clock as clock
from tests.studio_storage_supervision_support import ledger as ledger
from tools.host_limits import time_limit

ADMIN = StorageRequester(principal_id="operator", roles=("studio.admin",))
DOWNLOAD: ArtifactRoute = "/api/studio/jobs/{job_id}/artifacts/{artifact_path:path}"
RESTORE: ArtifactRoute = "/api/studio/training/weight-restore"


@pytest.fixture
def sealed(ledger: StudioJobLedger) -> Path:
    """Return the root of a completed job sealed by the real authority."""
    stop(started(ledger))
    assert finish(ledger, request(FILES), list(FILES.values())).reply == "sealed"
    return ledger.path.parent / JOB


def _read(
    authority: Authority,
    path: str,
    *,
    route: ArtifactRoute = DOWNLOAD,
    requester: StorageRequester | None = ADMIN,
    job_id: str = JOB,
) -> StudioJobArtifactPayload:
    return exchange_artifact(
        authority.connect(),
        artifact_request("default", job_id, path, route=route, requester=requester),
        expected_service_uid=os.getuid(),
        max_bytes=authority.services.frame_max_bytes,
        deadline=time.monotonic() + time_limit(300),
    )


@pytest.mark.parametrize("route", [DOWNLOAD, RESTORE])
def test_every_declared_artefact_is_served_exactly(
    ledger: StudioJobLedger, sealed: Path, route: ArtifactRoute
) -> None:
    """Bytes, size and digest match the declaration, the empty artefact included."""
    authority = Authority(ledger)
    for name, payload in FILES.items():
        served = _read(authority, name, route=route)
        assert (served.artifact.relative_path, served.payload) == (name, payload)
        assert served.artifact.size_bytes == len(payload)
    authority.join()
    assert {event.route for event in authority.audit.events} == {route}


def test_another_workspace_is_never_served(ledger: StudioJobLedger, sealed: Path) -> None:
    """A read naming another workspace is refused before any lookup."""
    authority = Authority(ledger)
    with pytest.raises(EOFError):
        exchange_artifact(
            authority.connect(),
            artifact_request("elsewhere", JOB, "weights.bin", route=DOWNLOAD, requester=ADMIN),
            expected_service_uid=os.getuid(),
            max_bytes=FRAME,
            deadline=time.monotonic() + time_limit(300),
        )
    authority.join(expected=(ValueError,))


def test_policy_and_declarations_bound_what_is_served(
    ledger: StudioJobLedger, sealed: Path
) -> None:
    """Non-admins are denied; unknown jobs, undeclared and escaping paths are not found."""
    authority = Authority(ledger)
    for requester in (None, StorageRequester(principal_id="viewer", roles=())):
        with pytest.raises(PermissionError):
            _read(authority, "weights.bin", requester=requester)
    for path, job_id in (
        ("absent.bin", JOB),
        ("../weights.bin", JOB),
        ("weights.bin", "sj_" + "0" * 16),
    ):
        with pytest.raises(KeyError):
            _read(authority, path, job_id=job_id)
    authority.join()


@pytest.mark.parametrize("damage", ["changed", "grown", "removed", "linked", "pipe"])
def test_untrusted_sealed_bytes_are_unavailable(
    ledger: StudioJobLedger, sealed: Path, tmp_path: Path, damage: str
) -> None:
    """Changed, resized, missing, linked or non-regular sealed files are never served."""
    target = sealed / "reports" / "summary.json"
    if damage in ("changed", "grown"):
        target.chmod(0o600)
        target.write_bytes(b'{"ok": nope}' if damage == "changed" else b'{"ok": true} ')
    elif damage == "removed":
        target.unlink()
    elif damage == "pipe":
        target.unlink()
        os.mkfifo(target)
    else:
        outside = tmp_path / "outside.json"
        outside.write_bytes(FILES["reports/summary.json"])
        target.unlink()
        target.symlink_to(outside)
    authority = Authority(ledger)
    with pytest.raises(StudioJobArtifactUnavailable):
        _read(authority, "reports/summary.json")
    assert _read(authority, "weights.bin").payload == FILES["weights.bin"]
    authority.join()


def test_artifacts_span_frames_and_obey_the_content_budget(ledger: StudioJobLedger) -> None:
    """A small frame preserves large content; a separate content budget refuses it."""
    stop(started(ledger))
    large = {"large.bin": bytes(range(256)) * 12}
    assert finish(ledger, request(large), list(large.values())).reply == "sealed"
    authority = Authority(ledger, frame_max_bytes=2048)
    assert _read(authority, "large.bin").payload == large["large.bin"]
    authority.services = replace(authority.services, max_artifact_bytes=2048)
    with pytest.raises(StudioJobArtifactUnavailable):
        _read(authority, "large.bin")
    authority.join()


def test_empty_sealed_artifact_returns_metadata_without_a_content_frame(
    ledger: StudioJobLedger,
) -> None:
    """A real zero-byte finish and read preserve the declared empty payload."""
    stop(started(ledger))
    files = {"empty.bin": b""}
    assert finish(ledger, request(files), list(files.values())).reply == "sealed"
    authority = Authority(ledger)
    observed = _read(authority, "empty.bin")
    assert observed.payload == b""
    assert observed.artifact.size_bytes == 0
    authority.join()


@pytest.mark.parametrize(
    "route",
    [
        "/api/candidates/jobs/{job_id}/artifacts/{artifact_path:path}",
        "/api/graph/jobs/{job_id}/result",
    ],
)
def test_scientific_result_routes_refuse_a_sealed_ordinary_job(
    ledger: StudioJobLedger, sealed: Path, route: ArtifactRoute
) -> None:
    """An ordinary sealed job cannot impersonate a candidate or network result."""
    record = ledger.record(JOB, workspace="default")
    assert record.admission.get("candidate_operation") not in ("simulate", "review")
    authority = Authority(ledger)
    with pytest.raises(KeyError):
        _read(authority, "weights.bin", route=route)
    assert _read(authority, "weights.bin").payload == FILES["weights.bin"]
    authority.join()


@pytest.mark.parametrize("limit", [0, -1, True])
def test_invalid_artifact_service_budget_closes_the_real_channel_before_any_read(
    ledger: StudioJobLedger,
    limit: int,
) -> None:
    """A nonpositive or Boolean operator limit cannot start an artifact exchange."""
    channel, peer = socket.socketpair()
    with peer, pytest.raises(ValueError, match="invalid artifact content limit"):
        serve_artifact_read(
            channel,
            ledger=ledger,
            gateway=PolicyGateway(InMemoryAuditSink()),
            workspace="default",
            expected_api_uid=os.getuid(),
            max_bytes=FRAME,
            max_artifact_bytes=limit,
            deadline=time.monotonic() + time_limit(300),
        )
    assert channel.fileno() == -1


def test_empty_artifact_service_workspace_closes_the_channel_before_any_read(
    ledger: StudioJobLedger,
) -> None:
    """A missing operator workspace cannot start a public artifact handler."""
    channel, peer = socket.socketpair()
    with peer, pytest.raises(ValueError, match="storage workspace must be nonempty"):
        serve_artifact_read(
            channel,
            ledger=ledger,
            gateway=PolicyGateway(InMemoryAuditSink()),
            workspace="",
            expected_api_uid=os.getuid(),
            max_bytes=FRAME,
            deadline=time.monotonic() + time_limit(300),
        )
    assert channel.fileno() == -1


def test_artifact_handler_independently_binds_the_requested_workspace(
    ledger: StudioJobLedger, sealed: Path
) -> None:
    """The public handler refuses another workspace over an actual client exchange."""
    channel, peer = socket.socketpair()
    failures: list[BaseException] = []

    def serve() -> None:
        """Serve one artefact-read request and record any failure."""
        try:
            serve_artifact_read(
                channel,
                ledger=ledger,
                gateway=PolicyGateway(InMemoryAuditSink()),
                workspace="default",
                expected_api_uid=os.getuid(),
                max_bytes=FRAME,
                deadline=time.monotonic() + time_limit(300),
            )
        except BaseException as exc:
            failures.append(exc)
        finally:
            ledger.close()

    thread = threading.Thread(target=serve)
    thread.start()
    try:
        with pytest.raises(EOFError):
            exchange_artifact(
                peer,
                artifact_request("elsewhere", JOB, "weights.bin", route=DOWNLOAD, requester=ADMIN),
                expected_service_uid=os.getuid(),
                max_bytes=FRAME,
                deadline=time.monotonic() + time_limit(300),
            )
    finally:
        thread.join(timeout=time_limit(300))
    assert not thread.is_alive()
    assert [type(error) for error in failures] == [ValueError]
    assert str(failures[0]) == "storage request does not match configured workspace"
    assert channel.fileno() == -1
