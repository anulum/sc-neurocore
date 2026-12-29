# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests for the storage recording client's acknowledgement refusals

"""The storage recording client refuses a request without its actor and a reply that does not fit."""

from __future__ import annotations

import os
import socket
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Literal

import pytest

from sc_neurocore.studio.platform.recording_upload_state import RecordingConflict, RecordingQuota
from sc_neurocore.studio.platform.policy_models import Principal
from sc_neurocore.studio.platform.storage_peer import read_verified_frame, write_verified_frame
from sc_neurocore.studio.platform.storage_recording_client import IsolatedRecordingUploads
from sc_neurocore.studio.platform.storage_recording_protocol import (
    STAGE_ROUTES,
    StagingReceipt,
    StagingRequest,
)
from sc_neurocore.studio.platform.storage_requester import delegated
from tools.host_limits import time_limit

FRAME_MAX_BYTES = 1 << 16
UPLOAD = "ab" * 24
OTHER_UPLOAD = "cd" * 24


@contextmanager
def _replaying_peer(
    upload_id: str | None,
    offset: int | None,
    sealed: bool | None,
    *,
    outcome: Literal["ok", "missing", "conflict", "quota"] = "ok",
    answers: str | None = None,
    received: list[StagingRequest] | None = None,
) -> Iterator[Callable[[], socket.socket]]:
    """Yield a ``connect`` whose peer answers one request with a recorded reply.

    The far end of a real Unix socket pair reads the client's verified request
    frame and answers with a receipt carrying the given outcome and upload
    state, for that request or for the request named in ``answers``. The peer
    check sees this process's own user on both ends. The request itself is
    added to ``received``.
    """
    client_end, peer_end = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    uid = os.getuid()

    def serve() -> None:
        """Answer the single request with the recorded receipt."""
        with peer_end:
            deadline = time.monotonic() + time_limit(300)
            request = StagingRequest.model_validate_json(
                read_verified_frame(
                    peer_end, expected_uid=uid, max_bytes=FRAME_MAX_BYTES, deadline=deadline
                )
            )
            if received is not None:
                received.append(request)
            receipt = StagingReceipt(
                request_id=answers or request.request_id,
                outcome=outcome,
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
        server.join(timeout=time_limit(300))
        client_end.close()


def _uploads(connect: Callable[[], socket.socket]) -> IsolatedRecordingUploads:
    """Return the client under test over ``connect``."""
    return IsolatedRecordingUploads(
        connect,
        workspace="workspace",
        service_uid=os.getuid(),
        frame_max_bytes=FRAME_MAX_BYTES,
        timeout_seconds=time_limit(300),
    )


def _seal(connect: Callable[[], socket.socket]) -> None:
    """Seal ``UPLOAD`` as an authenticated actor on the seal route."""
    method, route = STAGE_ROUTES["seal"]
    with delegated(Principal("actor"), method=method, route=route, request_id="trace"):
        _uploads(connect).seal("actor", UPLOAD)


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


def test_a_reply_to_another_request_is_refused() -> None:
    """A complete reply that names another request is not taken for the answer."""
    with (
        _replaying_peer(UPLOAD, 4, True, answers="another") as connect,
        pytest.raises(ValueError, match="^storage recording reply does not match its request$"),
    ):
        _seal(connect)


@pytest.mark.parametrize(
    ("outcome", "error"),
    [("missing", KeyError), ("conflict", RecordingConflict), ("quota", RecordingQuota)],
)
def test_a_refusal_of_the_authority_reaches_the_caller_as_its_own_error(
    outcome: Literal["missing", "conflict", "quota"], error: type[Exception]
) -> None:
    """Each refusal the storage authority can answer has its own exception."""
    with (
        _replaying_peer(None, None, None, outcome=outcome) as connect,
        pytest.raises(error),
    ):
        _seal(connect)


def test_an_upload_is_discarded_on_a_bare_acknowledgement() -> None:
    """The authority is asked to discard the upload, which leaves no state to acknowledge."""
    method, route = STAGE_ROUTES["discard"]
    received: list[StagingRequest] = []
    with (
        _replaying_peer(None, None, None, received=received) as connect,
        delegated(Principal("actor"), method=method, route=route, request_id="trace"),
    ):
        _uploads(connect).discard("actor", UPLOAD)
    assert [(request.action, request.upload_id) for request in received] == [("discard", UPLOAD)]


@pytest.mark.parametrize("fault", ["no request", "another actor", "another route"])
def test_an_operation_without_its_actor_and_route_sends_nothing(fault: str) -> None:
    """The client asks the authority only for the actor and the route of the current request."""
    near, far = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    uploads = _uploads(lambda: near)
    method, route = STAGE_ROUTES["discard" if fault == "another route" else "seal"]
    with far:
        with near, pytest.raises(PermissionError, match="its authenticated actor and route$"):
            if fault == "no request":
                uploads.seal("actor", UPLOAD)
            actor = "other" if fault == "another actor" else "actor"
            with delegated(Principal(actor), method=method, route=route, request_id="trace"):
                uploads.seal("actor", UPLOAD)
        far.settimeout(time_limit(300))
        assert far.recv(1) == b""
