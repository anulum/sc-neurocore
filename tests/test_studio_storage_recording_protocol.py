# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests for the storage recording request fields of each operation

"""A staging request carries exactly the fields of its one operation, as the authority reads it."""

from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from sc_neurocore.studio.platform.storage_recording_protocol import StagingRequest

UPLOAD = "ab" * 24
SOURCE = {"kind": "slog", "size": 64, "sha256": "0" * 64}


def _wire(action: str, **fields: object) -> bytes:
    """Encode one staging request as the storage authority receives it on its socket.

    Parameters
    ----------
    action : str
        The staging operation the request names.
    **fields : object
        The operation's own fields.

    Returns
    -------
    bytes
        The UTF-8 JSON frame body.
    """
    body: dict[str, object] = {
        "request_id": "trace",
        "workspace": "workspace",
        "requester": {"principal_id": "operator", "roles": ["studio.admin"]},
        "action": action,
        **fields,
    }
    return json.dumps(body).encode("utf-8")


@pytest.mark.parametrize(
    "frame",
    [
        _wire("open", source=SOURCE),
        _wire("append", upload_id=UPLOAD, offset=0, chunk_bytes=64),
        _wire("seal", upload_id=UPLOAD),
        _wire("discard", upload_id=UPLOAD),
    ],
    ids=["open", "append", "seal", "discard"],
)
def test_each_operation_with_its_own_fields_is_read(frame: bytes) -> None:
    """Read a request that carries exactly its operation's fields.

    Parameters
    ----------
    frame : bytes
        The request as it arrives.
    """
    request = StagingRequest.model_validate_json(frame)
    assert request.action == json.loads(frame)["action"]


@pytest.mark.parametrize(
    ("frame", "reason"),
    [
        (_wire("open", source=SOURCE, upload_id=UPLOAD), "invalid open recording request"),
        (_wire("open"), "invalid open recording request"),
        (_wire("open", source=SOURCE, offset=0), "invalid open recording request"),
        (_wire("open", source=SOURCE, chunk_bytes=64), "invalid open recording request"),
        (_wire("append", offset=0, chunk_bytes=64), "requires an upload identifier"),
        (_wire("seal", upload_id=UPLOAD, source=SOURCE), "requires an upload identifier"),
        (_wire("append", upload_id=UPLOAD, chunk_bytes=64), "requires an offset and byte count"),
        (_wire("append", upload_id=UPLOAD, offset=0), "requires an offset and byte count"),
        (_wire("seal", upload_id=UPLOAD, offset=0), "unexpected recording request options"),
        (
            _wire("discard", upload_id=UPLOAD, chunk_bytes=64),
            "unexpected recording request options",
        ),
    ],
    ids=[
        "open-with-upload",
        "open-without-source",
        "open-with-offset",
        "open-with-byte-count",
        "append-without-upload",
        "seal-with-source",
        "append-without-offset",
        "append-without-byte-count",
        "seal-with-offset",
        "discard-with-byte-count",
    ],
)
def test_a_request_with_another_operations_fields_is_refused(frame: bytes, reason: str) -> None:
    """Refuse a request that lacks its operation's fields or carries another's.

    Parameters
    ----------
    frame : bytes
        The request as it arrives.
    reason : str
        The refusal the request model states.
    """
    with pytest.raises(ValidationError, match=reason):
        StagingRequest.model_validate_json(frame)
