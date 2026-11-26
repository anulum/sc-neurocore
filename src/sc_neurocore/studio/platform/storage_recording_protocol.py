# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Recording staging messages

"""Define bounded metadata for peer-verified recording staging."""

from __future__ import annotations

from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from sc_neurocore.studio.platform.recording_limits import RECORDING_CHUNK_BYTES
from sc_neurocore.studio.platform.storage_record_protocol import StorageRequester
from sc_neurocore.studio.recording_request import SourceDeclaration

RecordingStageAction = Literal["open", "append", "seal", "discard"]

OPEN_UPLOAD_ROUTE = "/api/recordings/uploads"
UPLOAD_ROUTE = "/api/recordings/uploads/{upload_id}"
SEAL_UPLOAD_ROUTE = "/api/recordings/uploads/{upload_id}/seal"
STAGE_ROUTES: dict[RecordingStageAction, tuple[str, str]] = {
    "open": ("POST", OPEN_UPLOAD_ROUTE),
    "append": ("PUT", UPLOAD_ROUTE),
    "seal": ("POST", SEAL_UPLOAD_ROUTE),
    "discard": ("DELETE", UPLOAD_ROUTE),
}


class StagingRequest(BaseModel):
    """One staging operation tied to an allowed Studio API request."""

    model_config = ConfigDict(extra="forbid", strict=True)

    schema_version: Literal["studio.storage.recording.v1"] = "studio.storage.recording.v1"
    operation: Literal["recording"] = "recording"
    request_id: Annotated[str, Field(min_length=1, max_length=128)]
    workspace: Annotated[str, Field(min_length=1, max_length=256)]
    requester: StorageRequester
    action: RecordingStageAction
    upload_id: Annotated[str, Field(pattern=r"^[0-9a-f]{48}$")] | None = None
    source: SourceDeclaration | None = None
    offset: Annotated[int, Field(ge=0)] | None = None
    chunk_bytes: Annotated[int, Field(gt=0, le=RECORDING_CHUNK_BYTES)] | None = None

    @model_validator(mode="after")
    def require_action_fields(self) -> Self:
        """Require the fields for exactly one operation."""
        extras = self.offset is not None or self.chunk_bytes is not None
        if self.action == "open":
            if self.upload_id is not None or self.source is None or extras:
                raise ValueError("invalid open recording request")
        elif self.upload_id is None or self.source is not None:
            raise ValueError("recording requires an upload identifier")
        elif self.action == "append":
            if self.offset is None or self.chunk_bytes is None:
                raise ValueError("recording append requires an offset and byte count")
        elif extras:
            raise ValueError("unexpected recording request options")
        return self


class StagingReceipt(BaseModel):
    """Current upload state, bound to the request that produced it."""

    model_config = ConfigDict(extra="forbid", strict=True)

    request_id: str
    outcome: Literal["ok", "missing", "conflict", "quota"]
    upload_id: str | None = None
    offset: int | None = None
    sealed: bool | None = None
