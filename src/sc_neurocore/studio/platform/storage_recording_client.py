# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Isolated recording staging client

"""Send validated recording chunks and custody operations to the storage authority."""

from __future__ import annotations

import secrets
import socket
import time
from collections.abc import Callable

from sc_neurocore.studio.platform.recording_upload_state import (
    RecordingConflict,
    RecordingDeclaration,
    RecordingQuota,
    RecordingUpload,
)
from sc_neurocore.studio.platform.storage_peer import read_verified_frame, write_verified_frame
from sc_neurocore.studio.platform.storage_recording_protocol import (
    STAGE_ROUTES,
    RecordingStageAction,
    StagingReceipt,
    StagingRequest,
)
from sc_neurocore.studio.platform.storage_requester import current_delegation
from sc_neurocore.studio.recording_request import SourceDeclaration


class IsolatedRecordingUploads:
    """Expose the staged recording operations over a trusted storage peer.

    Parameters
    ----------
    connect : Callable[[], socket.socket]
        Opens a connection to the storage service.
    workspace : str
        The configured workspace.
    service_uid : int
        Configured identity of the storage service.
    frame_max_bytes : int
        Largest frame in bytes.
    timeout_seconds : float
        Largest duration in seconds.
    """

    def __init__(
        self,
        connect: Callable[[], socket.socket],
        *,
        workspace: str,
        service_uid: int,
        frame_max_bytes: int,
        timeout_seconds: float,
    ) -> None:
        self._connect = connect
        self._workspace = workspace
        self._service_uid = service_uid
        self._frame_max_bytes = frame_max_bytes
        self._timeout_seconds = timeout_seconds

    def open(self, actor: str, declaration: RecordingDeclaration) -> RecordingUpload:
        """Reserve one declared upload in the authority."""
        receipt = self._exchange(
            actor,
            "open",
            source=SourceDeclaration(
                kind=declaration.kind, size=declaration.size, sha256=declaration.sha256
            ),
        )
        return self._state(receipt)

    def append(self, actor: str, upload_id: str, offset: int, chunk: bytes) -> RecordingUpload:
        """Send one chunk; the caller can repeat a lost acknowledgement."""
        receipt = self._exchange(actor, "append", upload_id=upload_id, offset=offset, chunk=chunk)
        return self._state(receipt)

    def seal(self, actor: str, upload_id: str) -> RecordingUpload:
        """Ask the authority to verify its complete stored file."""
        return self._state(self._exchange(actor, "seal", upload_id=upload_id))

    def discard(self, actor: str, upload_id: str) -> None:
        """Release storage reserved for the caller's upload."""
        self._exchange(actor, "discard", upload_id=upload_id)

    @staticmethod
    def _state(receipt: StagingReceipt) -> RecordingUpload:
        """Require a complete and bounded upload acknowledgement."""
        if receipt.upload_id is None or receipt.offset is None or receipt.sealed is None:
            raise ValueError("incomplete storage recording acknowledgement")
        return RecordingUpload(receipt.upload_id, receipt.offset, receipt.sealed)

    def _exchange(
        self,
        actor: str,
        action: RecordingStageAction,
        *,
        upload_id: str | None = None,
        source: SourceDeclaration | None = None,
        offset: int | None = None,
        chunk: bytes | None = None,
    ) -> StagingReceipt:
        """Bind the requested operation to the exact actor and HTTP route."""
        delegated = current_delegation()
        if (
            delegated is None
            or delegated.requester is None
            or delegated.requester.principal_id != actor
            or (delegated.method, delegated.route) != STAGE_ROUTES[action]
        ):
            raise PermissionError("recording operation requires its authenticated actor and route")
        request = StagingRequest(
            request_id=secrets.token_hex(16),
            workspace=self._workspace,
            requester=delegated.requester,
            action=action,
            upload_id=upload_id,
            source=source,
            offset=offset,
            chunk_bytes=None if chunk is None else len(chunk),
        )
        deadline = time.monotonic() + self._timeout_seconds
        with self._connect() as channel:
            write_verified_frame(
                channel,
                request.model_dump_json().encode("utf-8"),
                expected_uid=self._service_uid,
                max_bytes=self._frame_max_bytes,
                deadline=deadline,
            )
            if chunk is not None:
                for start in range(0, len(chunk), self._frame_max_bytes):
                    write_verified_frame(
                        channel,
                        chunk[start : start + self._frame_max_bytes],
                        expected_uid=self._service_uid,
                        max_bytes=self._frame_max_bytes,
                        deadline=deadline,
                    )
            reply = StagingReceipt.model_validate_json(
                read_verified_frame(
                    channel,
                    expected_uid=self._service_uid,
                    max_bytes=self._frame_max_bytes,
                    deadline=deadline,
                )
            )
        if reply.request_id != request.request_id:
            raise ValueError("storage recording reply does not match its request")
        if reply.outcome == "missing":
            raise KeyError("recording upload not found")
        if reply.outcome == "conflict":
            raise RecordingConflict("recording upload conflicts with committed data")
        if reply.outcome == "quota":
            raise RecordingQuota("recording upload quota exhausted")
        if action not in {"open", "discard"} and reply.upload_id != upload_id:
            raise ValueError("storage recording acknowledgement names a different upload")
        return reply
