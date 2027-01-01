# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — API client for storage cancellation

"""Ask the storage authority to record a cancellation; repeat on a lost reply."""

from __future__ import annotations

import secrets
import socket

from sc_neurocore.studio.platform.jobs_models import StudioJobRecord
from sc_neurocore.studio.platform.jobs_snapshot import decode_job_snapshot
from sc_neurocore.studio.platform.storage_cancel_protocol import (
    CANCEL_SCHEMA_VERSION,
    CancelAuthorizedRoute,
    StorageCancelRequest,
    decode_cancel_response,
    encode_cancel_message,
)
from sc_neurocore.studio.platform.storage_peer import write_verified_frame
from sc_neurocore.studio.platform.storage_record_protocol import StorageRequester
from sc_neurocore.studio.platform.storage_snapshot import storage_job_record
from sc_neurocore.studio.platform.storage_view_content import read_view_content, view_content_limit


def cancel_request(
    workspace: str,
    job_id: str,
    *,
    requester: StorageRequester | None,
    authorized_route: CancelAuthorizedRoute | None = None,
) -> StorageCancelRequest:
    """Build a cancellation with a fresh random request ID."""
    return StorageCancelRequest(
        schema_version=CANCEL_SCHEMA_VERSION,
        operation="cancel",
        request_id=secrets.token_hex(16),
        workspace=workspace,
        requester=requester,
        job_id=job_id,
        authorized_route=authorized_route,
    )


def exchange_cancel(
    channel: socket.socket,
    request: StorageCancelRequest,
    *,
    expected_service_uid: int,
    max_bytes: int,
    deadline: float,
    max_content_bytes: int | None = None,
) -> StudioJobRecord:
    """Run one cancellation over a connected, exclusively owned stream.

    Individual frames obey ``max_bytes``; the complete snapshot independently
    obeys ``max_content_bytes``, defaulting to event custody plus one frame.

    Parameters
    ----------
    channel : socket.socket
        Connected stream that belongs to this exchange alone.
    request : StorageCancelRequest
        The request that is sent or answered.
    expected_service_uid : int
        Configured identity of the storage service.
    max_bytes : int
        Largest frame in bytes.
    deadline : float
        Reading of the monotonic clock at which the exchange has to be finished.
    max_content_bytes : int | None, default=None
        Largest complete record in bytes; the limit of event custody and one frame without it.

    Returns
    -------
    StudioJobRecord
        The job's complete record after the request.

    Raises
    ------
    ValueError
        The reply is malformed, answers another request, or names another job.

    Notes
    -----
    A called function raises ``PermissionError``: the peer is not the configured storage identity,
    or policy denied.

    A called function raises ``KeyError``: the job is not in the workspace.

    A called function raises ``TimeoutError`` or ``EOFError`` or ``OSError``: the exchange failed;
    repeating the request is safe.
    """
    with channel:
        content_limit = view_content_limit(max_bytes, max_content_bytes)
        write_verified_frame(
            channel,
            encode_cancel_message(request),
            expected_uid=expected_service_uid,
            max_bytes=max_bytes,
            deadline=deadline,
        )
        reply = read_view_content(
            channel,
            expected_uid=expected_service_uid,
            frame_max_bytes=max_bytes,
            content_schema=CANCEL_SCHEMA_VERSION,
            request_id=request.request_id,
            max_content_bytes=content_limit,
            deadline=deadline,
        )
    response = decode_cancel_response(reply, request=request, max_bytes=content_limit)
    # An answered cancellation always carries its record.
    record = decode_job_snapshot(response.record or {})
    if record.job_id != request.job_id or record.workspace != request.workspace:
        raise ValueError("storage cancel record does not match the request")
    return storage_job_record(record)


__all__ = ["cancel_request", "exchange_cancel"]
