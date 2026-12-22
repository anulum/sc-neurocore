# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Transfer of admitted recording seeds

"""Copy an exact authority-pinned recording into the isolated generation."""

from __future__ import annotations

import secrets
import socket
from sqlite3 import Error as LedgerReadError
import time
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from sc_neurocore.studio.platform.jobs_ledger import StudioJobLedger
from sc_neurocore.studio.platform.jobs_models import StudioJobArtifact
from sc_neurocore.studio.platform.policy_gateway import PolicyGateway
from sc_neurocore.studio.platform.policy_models import Principal
from sc_neurocore.studio.platform.policy_routes import build_default_studio_route_policy_registry
from sc_neurocore.studio.platform.recording_artifact import (
    recording_job_limit,
    spool_verified_recording,
)
from sc_neurocore.studio.platform.recording_limits import RECORDING_SUFFIX
from sc_neurocore.studio.platform.recording_uploads import RecordingUploads
from sc_neurocore.studio.platform.storage_finish_chunks import stream_finish_artifact
from sc_neurocore.studio.platform.storage_generation_exchanges import GenerationRuntime
from sc_neurocore.studio.platform.storage_peer import read_verified_frame, write_verified_frame
from sc_neurocore.studio.platform.storage_record_protocol import StorageRequester
from sc_neurocore.studio.platform.storage_seed_files import ReceivedStorageSeedFile
from sc_neurocore.studio.recording_request import (
    RECORDING_SUBMIT_ROUTE,
    RecordingTask,
    SourceDeclaration,
)


class SeedTransferRequest(BaseModel):
    """A source declaration bound to an admitted job, requester and workspace."""

    model_config = ConfigDict(extra="forbid", strict=True)

    schema_version: Literal["studio.storage.recording-seed.v1"] = "studio.storage.recording-seed.v1"
    operation: Literal["recording_seed"] = "recording_seed"
    request_id: Annotated[str, Field(pattern=r"^[0-9a-f]{32}$")]
    job_id: Annotated[str, Field(pattern=r"^sj_[0-9a-f]{16}$")]
    workspace: Annotated[str, Field(min_length=1, max_length=256)]
    requester: StorageRequester
    source: SourceDeclaration


def serve_recording_seed(
    channel: socket.socket,
    frame: bytes,
    *,
    uploads: RecordingUploads,
    ledger: StudioJobLedger,
    gateway: PolicyGateway,
    workspace: str,
    expected_api_uid: int,
    frame_max_bytes: int,
    deadline: float,
) -> None:
    """Release pinned bytes only to the authorised generation for this job."""
    request = SeedTransferRequest.model_validate_json(frame)
    claim = request.requester
    if request.workspace != workspace:
        raise PermissionError("Studio recording seed is outside this workspace")
    policy = build_default_studio_route_policy_registry().policy_for("POST", RECORDING_SUBMIT_ROUTE)
    decision = gateway.authorize(
        policy,
        principal=Principal(claim.principal_id, frozenset(claim.roles)),
        route=RECORDING_SUBMIT_ROUTE,
        request_id=request.request_id,
    )
    # Named invariant (owner ruling 2026-12-18): the submission route asks for an identified
    # caller and for no role, and SeedTransferRequest always names its requester.
    if not decision.allowed:  # pragma: no cover - named invariant
        raise PermissionError("Studio recording seed transfer was refused")
    record = ledger.record(request.job_id, workspace=workspace)
    limit = recording_job_limit(record)
    if (
        record.owner != claim.principal_id
        or record.status != "pending"
        or limit is None
        or request.source.size > min(limit, uploads.limits.max_bytes)
    ):
        raise PermissionError("Studio recording seed has no matching job admission")
    with uploads.borrow_job_seed(
        claim.principal_id, request.job_id, request.source.recording()
    ) as seed:
        write_verified_frame(
            channel,
            request.request_id.encode("ascii"),
            expected_uid=expected_api_uid,
            max_bytes=frame_max_bytes,
            deadline=deadline,
        )
        while chunk := seed.stream.read(frame_max_bytes):
            write_verified_frame(
                channel,
                chunk,
                expected_uid=expected_api_uid,
                max_bytes=frame_max_bytes,
                deadline=deadline,
            )
    uploads.unpin(request.job_id)


def recording_seed_is_pending(ledger: StudioJobLedger, workspace: str, job_id: str) -> bool:
    """Keep a seed until the ledger can confirm the job no longer needs it."""
    try:
        return ledger.record(job_id, workspace=workspace).status == "pending"
    except KeyError:
        return False
    except LedgerReadError:
        return True


def pull_recording_seed(
    runtime: GenerationRuntime,
    job_id: str,
    requester: StorageRequester,
    task: RecordingTask,
) -> ReceivedStorageSeedFile:
    """Fetch bounded verified bytes into a private file for local spool staging."""
    source = task.request.source
    request = SeedTransferRequest(
        request_id=secrets.token_hex(16),
        job_id=job_id,
        workspace=runtime.workspace,
        requester=requester,
        source=source,
    )
    deadline = time.monotonic() + runtime.transfer_timeout_seconds
    with runtime.connect() as channel:
        write_verified_frame(
            channel,
            request.model_dump_json().encode("utf-8"),
            expected_uid=runtime.storage_uid,
            max_bytes=runtime.frame_max_bytes,
            deadline=deadline,
        )
        confirmation = read_verified_frame(
            channel,
            expected_uid=runtime.storage_uid,
            max_bytes=runtime.frame_max_bytes,
            deadline=deadline,
        )
        if confirmation != request.request_id.encode("ascii"):
            raise ValueError("recording seed reply does not match the generation request")
        artifact = StudioJobArtifact(
            relative_path=f"recording{RECORDING_SUFFIX[source.kind]}",
            size_bytes=source.size,
            sha256=source.sha256,
        )
        data = spool_verified_recording(
            artifact,
            stream_finish_artifact(
                channel,
                size_bytes=source.size,
                sha256=source.sha256,
                expected_api_uid=runtime.storage_uid,
                frame_max_bytes=runtime.frame_max_bytes,
                deadline=deadline,
            ),
            max_bytes=task.max_bytes,
        )
    return ReceivedStorageSeedFile(artifact.relative_path, data.stream, source.size, source.sha256)
