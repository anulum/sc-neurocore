# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests for the storage recording client's acknowledgement refusals

"""The storage recording client refuses a damaged acknowledgement from its storage peer."""

from __future__ import annotations

import os
import socket
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager

import pytest

from sc_neurocore.studio.platform.policy_models import Principal
from sc_neurocore.studio.platform.storage_peer import read_verified_frame, write_verified_frame
from sc_neurocore.studio.platform.storage_recording_client import IsolatedRecordingUploads
from sc_neurocore.studio.platform.storage_recording_protocol import (
    STAGE_ROUTES,
    StagingReceipt,
    StagingRequest,
)
from sc_neurocore.studio.platform.storage_requester import delegated

FRAME_MAX_BYTES = 1 << 16
UPLOAD = "ab" * 24
OTHER_UPLOAD = "cd" * 24


@contextmanager
def _replaying_peer(
    upload_id: str | None, offset: int | None, sealed: bool | None
) -> Iterator[Callable[[], socket.socket]]:
    """Yield a ``connect`` whose peer answers one request with a recorded reply.

    The far end of a real Unix socket pair reads the client's verified request
    frame and answers with an ``ok`` receipt for that request carrying the
    given upload state; the peer check sees this process's own user on both
    ends.
    """
    client_end, peer_end = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    uid = os.getuid()

    def serve() -> None:
        """Answer the single request with the recorded receipt."""
        with peer_end:
            deadline = time.monotonic() + 10.0
            request = StagingRequest.model_validate_json(
                read_verified_frame(
                    peer_end, expected_uid=uid, max_bytes=FRAME_MAX_BYTES, deadline=deadline
                )
            )
            receipt = StagingReceipt(
                request_id=request.request_id,
                outcome="ok",
                upload_id=upload_id,
                offset=offset,
                sealed=sealed,
            )
            write_verified_frame(
                peer_end,
                receipt.model_dump_json().encode("utf-8"),
                expected_uid=uid,
                max_bytes=FRAME_MAX_BYTES,
                deadline=deadline,
            )

    server = threading.Thread(target=serve, daemon=True)
    server.start()
    try:
        yield lambda: client_end
    finally:
        server.join(timeout=10.0)
        client_end.close()


def _seal(connect: Callable[[], socket.socket]) -> None:
    """Seal ``UPLOAD`` as an authenticated actor on the seal route."""
    uploads = IsolatedRecordingUploads(
        connect,
        workspace="workspace",
        service_uid=os.getuid(),
        frame_max_bytes=FRAME_MAX_BYTES,
        timeout_seconds=10.0,
    )
    method, route = STAGE_ROUTES["seal"]
    with delegated(Principal("actor"), method=method, route=route, request_id="trace"):
        uploads.seal("actor", UPLOAD)


@pytest.mark.parametrize(("offset", "sealed"), [(None, True), (4, None)], ids=["offset", "sealed"])
def test_an_acknowledgement_without_its_upload_state_is_refused(
    offset: int | None, sealed: bool | None
) -> None:
    """A reply for the upload that lacks its offset or its seal state is not an upload state.

    A reply without the upload itself is refused earlier, as naming another upload.
    """
    with (
        _replaying_peer(UPLOAD, offset, sealed) as connect,
        pytest.raises(ValueError, match="^incomplete storage recording acknowledgement$"),
    ):
        _seal(connect)


def test_an_acknowledgement_for_another_upload_is_refused() -> None:
    """A reply that names another upload than the one sealed is refused."""
    with (
        _replaying_peer(OTHER_UPLOAD, 4, True) as connect,
        pytest.raises(
            ValueError, match="^storage recording acknowledgement names a different upload$"
        ),
    ):
        _seal(connect)


def test_a_complete_acknowledgement_for_the_upload_is_accepted() -> None:
    """The same exchange with a complete reply for the sealed upload passes the checks."""
    with _replaying_peer(UPLOAD, 4, True) as connect:
        _seal(connect)
