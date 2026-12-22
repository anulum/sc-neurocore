# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Recording staging authority endpoint

"""Receive recording chunks only over the authorised storage channel."""

from __future__ import annotations

import socket

from sc_neurocore.studio.platform.policy_gateway import PolicyGateway
from sc_neurocore.studio.platform.policy_models import Principal
from sc_neurocore.studio.platform.policy_routes import build_default_studio_route_policy_registry
from sc_neurocore.studio.platform.recording_upload_state import (
    RecordingConflict,
    RecordingQuota,
    RecordingUpload,
)
from sc_neurocore.studio.platform.recording_uploads import RecordingUploads
from sc_neurocore.studio.platform.storage_peer import read_verified_frame, write_verified_frame
from sc_neurocore.studio.platform.storage_recording_protocol import (
    STAGE_ROUTES,
    StagingReceipt,
    StagingRequest,
)


def _perform(
    uploads: RecordingUploads, request: StagingRequest, data: bytes
) -> RecordingUpload | None:
    """Dispatch metadata that has already passed validation and policy checks."""
    actor = request.requester.principal_id
    if request.action == "open" and request.source is not None:
        return uploads.open(actor, request.source.recording())
    upload_id = request.upload_id
    # Named invariant (owner ruling 2026-12-18): StagingRequest refuses an open without its
    # source, and every other operation without its upload.
    if upload_id is None:  # pragma: no cover - named invariant
        raise ValueError("recording upload identifier is required")
    if request.action == "append" and request.offset is not None:
        return uploads.append(actor, upload_id, request.offset, data)
    if request.action == "seal":
        return uploads.seal(actor, upload_id)
    uploads.discard(actor, upload_id)
    return None


def serve_recording_stage(
    channel: socket.socket,
    metadata: bytes,
    *,
    uploads: RecordingUploads,
    gateway: PolicyGateway,
    workspace: str,
    expected_api_uid: int,
    frame_max_bytes: int,
    deadline: float,
) -> None:
    """Reauthorise staging at the storage authority and acknowledge committed bytes."""
    request = StagingRequest.model_validate_json(metadata)
    if request.workspace != workspace:
        raise ValueError("recording workspace does not match configured workspace")
    method, route = STAGE_ROUTES[request.action]
    policy = build_default_studio_route_policy_registry().policy_for(method, route)
    claimed = request.requester
    decision = gateway.authorize(
        policy,
        principal=Principal(claimed.principal_id, frozenset(claimed.roles)),
        route=route,
        request_id=request.request_id,
    )
    # Named invariant (owner ruling 2026-12-18): the staging routes ask for an identified
    # caller and for no role, and StagingRequest always names its requester.
    if not decision.allowed:  # pragma: no cover - named invariant
        raise PermissionError("storage recording policy refused")
    data = bytearray()
    remaining = request.chunk_bytes or 0
    while remaining:
        expected = min(frame_max_bytes, remaining)
        chunk = read_verified_frame(
            channel, expected_uid=expected_api_uid, max_bytes=expected, deadline=deadline
        )
        if len(chunk) != expected:
            raise ValueError("storage recording chunk length does not match")
        data.extend(chunk)
        remaining -= len(chunk)
    try:
        staged = _perform(uploads, request, bytes(data))
        reply = StagingReceipt(
            request_id=request.request_id,
            outcome="ok",
            upload_id=None if staged is None else staged.upload_id,
            offset=None if staged is None else staged.offset,
            sealed=None if staged is None else staged.sealed,
        )
    except KeyError:
        reply = StagingReceipt(request_id=request.request_id, outcome="missing")
    except RecordingConflict:
        reply = StagingReceipt(request_id=request.request_id, outcome="conflict")
    except RecordingQuota:
        reply = StagingReceipt(request_id=request.request_id, outcome="quota")
    write_verified_frame(
        channel,
        reply.model_dump_json().encode("utf-8"),
        expected_uid=expected_api_uid,
        max_bytes=frame_max_bytes,
        deadline=deadline,
    )
