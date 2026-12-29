# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests for recording custody at the storage service

"""The storage service stages recordings only for its own workspace and exactly as declared.

The service side is the production dispatch over real socket pairs, a real
upload store and a real ledger. The API side is the production client, or the
raw frames where a client would refuse to send them.
"""

from __future__ import annotations

import hashlib
import os
import socket
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
from pydantic import BaseModel, ValidationError

from sc_neurocore.studio.platform.jobs_ledger import StudioJobLedger
from sc_neurocore.studio.platform.policy_gateway import PolicyGateway
from sc_neurocore.studio.platform.policy_models import (
    InMemoryAuditSink,
    Principal,
    RouteVisibility,
)
from sc_neurocore.studio.platform.policy_routes import build_default_studio_route_policy_registry
from sc_neurocore.studio.platform.recording_limits import RecordingLimits
from sc_neurocore.studio.platform.recording_upload_state import (
    RecordingConflict,
    RecordingDeclaration,
)
from sc_neurocore.studio.platform.recording_uploads import RecordingUploads
from sc_neurocore.studio.platform.storage_dispatch import StorageServices, serve_operation
from sc_neurocore.studio.platform.storage_peer import read_verified_frame, write_verified_frame
from sc_neurocore.studio.platform.storage_record_protocol import StorageRequester
from sc_neurocore.studio.platform.storage_recording_client import IsolatedRecordingUploads
from sc_neurocore.studio.platform.storage_recording_protocol import (
    STAGE_ROUTES,
    RecordingStageAction,
    StagingRequest,
)
from sc_neurocore.studio.platform.storage_recording_seed import (
    SeedTransferRequest,
    recording_seed_is_pending,
)
from sc_neurocore.studio.platform.storage_requester import delegated
from sc_neurocore.studio.recording_request import RECORDING_SUBMIT_ROUTE, SourceDeclaration
from tools.host_limits import time_limit

FRAME = 4096
ACTOR = "alice"
CONTENT = b"recorded"
UPLOAD = "ab" * 24
JOB = "sj_" + "8" * 16


def _declaration() -> RecordingDeclaration:
    """Declare ``CONTENT`` as the recording to upload."""
    return RecordingDeclaration("npy", len(CONTENT), hashlib.sha256(CONTENT).hexdigest())


@pytest.fixture
def uploads(tmp_path: Path) -> Iterator[RecordingUploads]:
    """Provide the service's own upload store."""
    store = RecordingUploads(tmp_path, RecordingLimits())
    try:
        yield store
    finally:
        store.close()


@pytest.fixture
def ledger(tmp_path: Path) -> Iterator[StudioJobLedger]:
    """Provide the service's own job ledger."""
    authority = StudioJobLedger(root=tmp_path / "authority", supervisor="storage:1:1")
    try:
        yield authority
    finally:
        authority.close()


class Service:
    """Serve connections with the production dispatch and keep what each one refused."""

    def __init__(self, ledger: StudioJobLedger, uploads: RecordingUploads | None) -> None:
        """Hold the collaborators of a service for the workspace ``default``."""
        self.failures: list[BaseException] = []
        self._threads: list[threading.Thread] = []
        self._services = StorageServices(
            ledger=ledger,
            gateway=PolicyGateway(InMemoryAuditSink()),
            workspace="default",
            api_uid=os.getuid(),
            frame_max_bytes=FRAME,
            max_metadata_bytes=FRAME,
            max_seed_bytes=FRAME,
            max_seed_entries=1,
            max_manifest_bytes=FRAME,
            max_artifact_bytes=FRAME,
            max_artifact_entries=1,
            recordings=uploads,
        )

    def connect(self) -> socket.socket:
        """Return the API end of a connection served in its own thread."""
        client, service = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
        thread = threading.Thread(target=self._serve, args=(service,), daemon=True)
        self._threads.append(thread)
        thread.start()
        return client

    def _serve(self, channel: socket.socket) -> None:
        """Read the first frame as the listener does and dispatch it."""
        deadline = time.monotonic() + time_limit(300)
        try:
            with channel:
                frame = read_verified_frame(
                    channel, expected_uid=os.getuid(), max_bytes=FRAME, deadline=deadline
                )
                serve_operation(channel, frame, self._services, deadline=deadline)
        except (OSError, ValueError, EOFError) as refused:
            self.failures.append(refused)

    def refusal_of(self, *messages: BaseModel | bytes) -> str:
        """Send raw frames that must get no answer; return the reason the service kept."""
        with self.connect() as channel:
            for message in messages:
                write_verified_frame(
                    channel,
                    message if isinstance(message, bytes) else message.model_dump_json().encode(),
                    expected_uid=os.getuid(),
                    max_bytes=FRAME,
                    deadline=time.monotonic() + time_limit(300),
                )
            channel.settimeout(time_limit(300))
            assert channel.recv(1) == b""
        for thread in self._threads:
            thread.join(timeout=time_limit(300))
        (failure,) = self.failures
        return f"{type(failure).__name__}: {failure}"


def _as_actor(
    action: RecordingStageAction, service: Service, call: Callable[[IsolatedRecordingUploads], None]
) -> None:
    """Run ``call`` with the production client on the route of ``action``."""
    client = IsolatedRecordingUploads(
        service.connect,
        workspace="default",
        service_uid=os.getuid(),
        frame_max_bytes=FRAME,
        timeout_seconds=time_limit(300),
    )
    method, route = STAGE_ROUTES[action]
    with delegated(Principal(ACTOR), method=method, route=route, request_id="trace"):
        call(client)


def _staging(action: RecordingStageAction, **fields: object) -> StagingRequest:
    """Return a raw staging request of ``ACTOR`` in the service's workspace."""
    return StagingRequest.model_validate(
        {
            "request_id": "trace",
            "workspace": "default",
            "requester": StorageRequester(principal_id=ACTOR, roles=()),
            "action": action,
            **fields,
        }
    )


def _seed(workspace: str = "default") -> SeedTransferRequest:
    """Return a worker generation's request for the bytes of its recording."""
    declared = _declaration()
    return SeedTransferRequest(
        request_id="c" * 32,
        job_id=JOB,
        workspace=workspace,
        requester=StorageRequester(principal_id=ACTOR, roles=()),
        source=SourceDeclaration(kind=declared.kind, size=declared.size, sha256=declared.sha256),
    )


def test_a_discarded_upload_is_gone_from_the_service(
    ledger: StudioJobLedger, uploads: RecordingUploads
) -> None:
    """The client's discard releases the bytes the service holds."""
    held = uploads.open(ACTOR, _declaration())
    service = Service(ledger, uploads)
    _as_actor("discard", service, lambda client: client.discard(ACTOR, held.upload_id))
    with pytest.raises(KeyError):
        uploads.append(ACTOR, held.upload_id, 0, CONTENT)
    assert service.failures == []


def test_a_chunk_beyond_the_committed_bytes_is_a_conflict(
    ledger: StudioJobLedger, uploads: RecordingUploads
) -> None:
    """The conflict the upload store finds reaches the client as a conflict."""
    held = uploads.open(ACTOR, _declaration())
    service = Service(ledger, uploads)
    with pytest.raises(RecordingConflict):
        _as_actor("append", service, lambda client: _append(client, held.upload_id, offset=4))
    assert uploads.append(ACTOR, held.upload_id, 0, CONTENT).offset == len(CONTENT)


def _append(client: IsolatedRecordingUploads, upload_id: str, *, offset: int) -> None:
    """Send the end of ``CONTENT`` from ``offset`` on."""
    client.append(ACTOR, upload_id, offset, CONTENT[offset:])


def test_a_chunk_of_another_length_than_announced_commits_nothing(
    ledger: StudioJobLedger, uploads: RecordingUploads
) -> None:
    """The service takes no part of a chunk that is shorter than its request says."""
    held = uploads.open(ACTOR, _declaration())
    request = _staging("append", upload_id=held.upload_id, offset=0, chunk_bytes=len(CONTENT))
    refusal = Service(ledger, uploads).refusal_of(request, CONTENT[:4])
    assert refusal == "ValueError: storage recording chunk length does not match"
    assert uploads.append(ACTOR, held.upload_id, 0, CONTENT).offset == len(CONTENT)


@pytest.mark.parametrize("transfer", ["staging", "seed"])
def test_a_request_for_another_workspace_is_refused(
    ledger: StudioJobLedger, uploads: RecordingUploads, transfer: str
) -> None:
    """The workspace a request names never selects the workspace of the service."""
    request: BaseModel = (
        _seed("elsewhere")
        if transfer == "seed"
        else _staging("seal", upload_id=UPLOAD, workspace="elsewhere")
    )
    assert Service(ledger, uploads).refusal_of(request) == (
        "PermissionError: Studio recording seed is outside this workspace"
        if transfer == "seed"
        else "ValueError: recording workspace does not match configured workspace"
    )


@pytest.mark.parametrize("transfer", ["staging", "seed"])
def test_a_service_without_a_recording_store_refuses_recordings(
    ledger: StudioJobLedger, transfer: str
) -> None:
    """Neither an upload nor a seed is served by a service that holds no recordings."""
    request: BaseModel = _seed() if transfer == "seed" else _staging("seal", upload_id=UPLOAD)
    assert Service(ledger, None).refusal_of(request) == (
        "PermissionError: storage recording authority is unavailable"
    )


def test_a_seed_is_kept_until_the_ledger_can_rule_its_job_out(
    ledger: StudioJobLedger,
) -> None:
    """A job the ledger does not know needs no seed; an unreadable ledger decides nothing."""
    assert not recording_seed_is_pending(ledger, "default", JOB)
    ledger.close()
    ledger.path.write_bytes(b"not a database" * 100)
    assert recording_seed_is_pending(ledger, "default", JOB)


@pytest.mark.parametrize("action", ["append", "seal", "discard"])
def test_an_operation_on_an_upload_always_names_it(action: RecordingStageAction) -> None:
    """The request model refuses it, so the service never looks for an unnamed upload."""
    with pytest.raises(ValidationError, match="requires an upload identifier"):
        _staging(action)


def test_an_open_always_declares_its_source() -> None:
    """The request model refuses it, so no open goes on as an operation on an unnamed upload."""
    with pytest.raises(ValidationError, match="invalid open recording request"):
        _staging("open")


@pytest.mark.parametrize("route", [*STAGE_ROUTES.values(), ("POST", RECORDING_SUBMIT_ROUTE)])
def test_recording_routes_ask_only_for_an_identified_caller(route: tuple[str, str]) -> None:
    """No role is required, and a storage request always names its principal.

    The policy therefore refuses no request that reaches the recording handlers.
    """
    policy = build_default_studio_route_policy_registry().policy_for(*route)
    assert policy.visibility is RouteVisibility.AUTHENTICATED
    assert policy.required_roles == frozenset()
    decision = PolicyGateway(InMemoryAuditSink()).authorize(
        policy, principal=Principal(ACTOR), route=route[1]
    )
    assert decision.allowed
