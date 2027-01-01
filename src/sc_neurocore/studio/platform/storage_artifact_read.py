# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — storage authority sealed artefact reads

"""Serve one sealed artefact to the verified API after the route's policy.

Only an artefact the job's terminal record declares is served. Its bytes are
read from the authority's own sealed copy through held directory descriptors
that never follow a link, from a regular file this service owns, and must
match the declared size and SHA-256; anything else is ``unavailable``, never
a partial or substituted payload.
"""

from __future__ import annotations

import hashlib
from contextlib import contextmanager
import os
from itertools import chain
from pathlib import Path
import socket
from collections.abc import Iterator
from typing import BinaryIO
import stat

from sc_neurocore.studio.platform.jobs_ledger import StudioJobLedger
from sc_neurocore.studio.platform.jobs_models import StudioJobArtifact
from sc_neurocore.studio.platform.jobs_paths import (
    _find_artifact,
    _normalize_artifact_lookup_path,
)
from sc_neurocore.studio.platform.policy_gateway import PolicyGateway
from sc_neurocore.studio.platform.policy_models import Principal
from sc_neurocore.studio.platform.policy_routes import build_default_studio_route_policy_registry
from sc_neurocore.studio.platform.storage_artifact_protocol import (
    ARTIFACT_ROUTE_METHODS,
    ARTIFACT_SCHEMA_VERSION,
    StorageArtifactRequest,
    StorageArtifactResponse,
    decode_artifact_request,
    encode_artifact_message,
)
from sc_neurocore.studio.platform.storage_finish_protocol import FinishArtifact
from sc_neurocore.studio.platform.storage_peer import (
    read_verified_frame,
    require_storage_supervisor_identity,
    write_verified_frame,
)

from sc_neurocore.studio.platform.jobs_models import StudioJobArtifactUnavailable
from sc_neurocore.studio.platform.recording_artifact import (
    RecordingArtifact,
    recording_artifact_for,
    spool_verified_recording,
)
from sc_neurocore.studio.platform.recording_limits import RECORDING_CHUNK_BYTES
from sc_neurocore.studio.recording_request import RECORDING_ARTIFACT_ROUTE

_DIRECTORY = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
_FILE = os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC | os.O_NONBLOCK


@contextmanager
def _open_sealed_artifact(
    root: Path, job_id: str, artifact: StudioJobArtifact
) -> Iterator[BinaryIO]:
    """Open a regular file from held, link-free authority directories."""
    *directories, name = (job_id, *artifact.relative_path.split("/"))
    held: list[int] = []
    try:
        held.append(os.open(root, _DIRECTORY))
        for directory in directories:
            held.append(os.open(directory, _DIRECTORY, dir_fd=held[-1]))
        handle = os.open(name, _FILE, dir_fd=held[-1])
        with os.fdopen(handle, "rb") as stream:
            metadata = os.fstat(stream.fileno())
            if (
                not stat.S_ISREG(metadata.st_mode)
                or metadata.st_uid != os.geteuid()
                or metadata.st_size != artifact.size_bytes
            ):
                raise ValueError("sealed artefact metadata differs from the manifest")
            yield stream
    finally:
        for descriptor in reversed(held):
            os.close(descriptor)


def read_sealed_artifact(root: Path, job_id: str, artifact: StudioJobArtifact) -> bytes | None:
    """Read and verify a normal manifest-bound artifact."""
    try:
        with _open_sealed_artifact(root, job_id, artifact) as stream:
            payload = stream.read(artifact.size_bytes + 1)
    except (OSError, ValueError):
        return None
    if (
        len(payload) != artifact.size_bytes
        or hashlib.sha256(payload).hexdigest() != artifact.sha256
    ):
        return None
    return payload


def _answer_recording(
    ledger: StudioJobLedger,
    request: StorageArtifactRequest,
    *,
    allowed: bool,
    max_recording_bytes: int | None,
) -> tuple[StorageArtifactResponse, RecordingArtifact | None]:
    """Bind an owned recording to its terminal manifest before sending any bytes."""
    status = "forbidden"
    snapshot = None
    if allowed and request.requester is not None and max_recording_bytes is not None:
        try:
            record = ledger.record(request.job_id, workspace=request.workspace)
            artifact = recording_artifact_for(record, request.requester.principal_id)
            if artifact.relative_path != request.relative_path:
                raise KeyError(request.relative_path)
            with _open_sealed_artifact(ledger.path.parent, request.job_id, artifact) as stream:
                snapshot = spool_verified_recording(
                    artifact,
                    iter(lambda: stream.read(RECORDING_CHUNK_BYTES), b""),
                    max_bytes=max_recording_bytes,
                )
        except KeyError:
            status = "not_found"
        except (StudioJobArtifactUnavailable, OSError, ValueError):
            status = "unavailable"
        else:
            status = "ok"
    declared = (
        None
        if snapshot is None
        else {
            "relative_path": snapshot.artifact.relative_path,
            "size_bytes": snapshot.artifact.size_bytes,
            "sha256": snapshot.artifact.sha256,
        }
    )
    return StorageArtifactResponse.model_validate(
        {
            "schema_version": ARTIFACT_SCHEMA_VERSION,
            "operation": "artifact",
            "request_id": request.request_id,
            "status": status,
            "artifact": declared,
        },
        strict=True,
    ), snapshot


def _answer(
    ledger: StudioJobLedger,
    request: StorageArtifactRequest,
    *,
    allowed: bool,
    max_artifact_bytes: int,
) -> tuple[StorageArtifactResponse, bytes]:
    status = "forbidden"
    declared: FinishArtifact | None = None
    payload = b""
    if allowed:
        try:
            record = ledger.record(request.job_id, workspace=request.workspace)
            if request.route == "/api/graph/jobs/{job_id}/result" and (
                request.requester is None
                or record.owner != request.requester.principal_id
                or record.kind != "analysis"
                or record.admission.get("graph_operation") != "simulate"
                or request.relative_path != "graph/result.json"
            ):
                raise KeyError(request.job_id)
            if request.route == "/api/candidates/jobs/{job_id}/artifacts/{artifact_path:path}" and (
                request.requester is None
                or record.owner != request.requester.principal_id
                or record.kind != "analysis"
                or record.admission.get("candidate_operation") not in ("simulate", "review")
            ):
                raise KeyError(request.job_id)
            artifact = _find_artifact(
                record.artifacts, _normalize_artifact_lookup_path(request.relative_path)
            )
        except KeyError:
            status = "not_found"
        else:
            sealed = (
                read_sealed_artifact(ledger.path.parent, request.job_id, artifact)
                if artifact.size_bytes <= max_artifact_bytes
                else None
            )
            if sealed is None:
                status = "unavailable"
            else:
                status, payload = "ok", sealed
                declared = FinishArtifact(
                    relative_path=artifact.relative_path,
                    size_bytes=artifact.size_bytes,
                    sha256=artifact.sha256,
                )
    response = StorageArtifactResponse.model_validate(
        {
            "schema_version": ARTIFACT_SCHEMA_VERSION,
            "operation": "artifact",
            "request_id": request.request_id,
            "status": status,
            "artifact": None if declared is None else declared.model_dump(),
        },
        strict=True,
    )
    return response, payload


def serve_artifact_read(
    channel: socket.socket,
    *,
    ledger: StudioJobLedger,
    gateway: PolicyGateway,
    workspace: str,
    expected_api_uid: int,
    max_bytes: int,
    deadline: float,
    initial_frame: bytes | None = None,
    max_artifact_bytes: int = 64 * 1024 * 1024,
    max_recording_bytes: int | None = None,
) -> None:
    """Serve one peer-verified sealed artefact read.

    Parameters
    ----------
    channel : socket.socket
        Connected Unix stream, closed by this handler on every outcome.
    ledger : StudioJobLedger
        Existing authority; its root holds the sealed copies.
    gateway : PolicyGateway
        Existing authorisation owner with its audit sink.
    workspace : str
        Nonempty server-bound workspace.
    expected_api_uid : int
        Configured API identity.
    max_bytes : int
        Frame ceiling for metadata and each content chunk.
    deadline : float
        Absolute monotonic wire deadline.
    initial_frame : bytes | None, default=None
        First frame already read by the owning listener, if any.
    max_artifact_bytes : int, default=64 * 1024 * 1024
        Independent complete-content ceiling, checked before opening a seal.
    max_recording_bytes : int | None, default=None
        Largest recording in bytes; none is read without it.

    Raises
    ------
    ValueError
        Configuration, request or workspace is invalid; nothing is answered.

    Notes
    -----
    A called function raises ``PermissionError``: the peer is not the configured API.

    A called function raises ``TimeoutError`` or ``EOFError`` or ``OSError``: wire transfer fails;
    reading again is safe.

    A called function raises ``AuditSinkError``: the policy audit cannot persist its decision;
    nothing is read.
    """
    with channel:
        if type(max_artifact_bytes) is not int or max_artifact_bytes <= 0:
            raise ValueError("invalid artifact content limit")
        if not isinstance(workspace, str) or not workspace:
            raise ValueError("storage workspace must be nonempty")
        require_storage_supervisor_identity(channel, expected_uid=expected_api_uid)
        frame = initial_frame
        if frame is None:
            frame = read_verified_frame(
                channel, expected_uid=expected_api_uid, max_bytes=max_bytes, deadline=deadline
            )
        request = decode_artifact_request(frame, max_bytes=max_bytes)
        if request.workspace != workspace:
            raise ValueError("storage request does not match configured workspace")
        requester = request.requester
        principal = (
            None
            if requester is None
            else Principal(requester.principal_id, frozenset(requester.roles))
        )
        decision = gateway.authorize(
            build_default_studio_route_policy_registry().policy_for(
                ARTIFACT_ROUTE_METHODS[request.route], request.route
            ),
            principal=principal,
            route=request.route,
            request_id=request.request_id,
        )
        if request.route == RECORDING_ARTIFACT_ROUTE:
            response, snapshot = _answer_recording(
                ledger,
                request,
                allowed=decision.allowed,
                max_recording_bytes=max_recording_bytes,
            )
            try:
                frames = () if snapshot is None else snapshot.chunks(max_bytes)
                for frame_bytes in chain((encode_artifact_message(response),), frames):
                    write_verified_frame(
                        channel,
                        frame_bytes,
                        expected_uid=expected_api_uid,
                        max_bytes=max_bytes,
                        deadline=deadline,
                    )
            finally:
                if snapshot is not None:
                    snapshot.stream.close()
            return
        response, payload = _answer(
            ledger, request, allowed=decision.allowed, max_artifact_bytes=max_artifact_bytes
        )
        for frame_bytes in chain(
            (encode_artifact_message(response),),
            (payload[offset : offset + max_bytes] for offset in range(0, len(payload), max_bytes)),
        ):
            write_verified_frame(
                channel,
                frame_bytes,
                expected_uid=expected_api_uid,
                max_bytes=max_bytes,
                deadline=deadline,
            )


__all__ = ["read_sealed_artifact", "serve_artifact_read"]
