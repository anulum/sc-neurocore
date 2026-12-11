# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Authenticated project dataset records

"""Validate the path-free dataset metadata returned by the Bridge and the project store."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from sc_neurocore.studio.recording_request import EventRecordingKind

Digest = Annotated[str, Field(pattern=r"^sha256:[0-9a-f]{64}$")]
DatasetId = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
Revision = Annotated[int, Field(gt=0)]


class DatasetBlobRef(BaseModel):
    """Preserve a complete observed content reference without resolving it."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    digest: Digest
    byte_length: Annotated[str, Field(pattern=r"^(0|[1-9][0-9]{0,18})$")]
    media_type: Annotated[str, Field(min_length=1, max_length=128)]
    digest_basis: Literal["raw_bytes", "jcs_content"]
    schema_id: Annotated[str, Field(min_length=1, max_length=256)] | None = None


class DatasetApproval(BaseModel):
    """One exact conversion, its authenticated manifest and the selected authority scope."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    source: DatasetBlobRef
    target: DatasetBlobRef
    verdict: Literal["lossless-verified", "loss-quantified", "infeasible"]
    conversion: DatasetBlobRef
    inventory: DatasetBlobRef
    manifest: DatasetBlobRef
    signature: DatasetBlobRef
    policy: DatasetBlobRef
    evaluation_mode: Literal["current", "historical"]
    evaluation_time: Annotated[str, Field(min_length=1, max_length=128)]
    current_eligibility: Literal["eligible", "refused"]


class ProjectDataset(BaseModel):
    """Server-created association of an actor-owned import with a saved project revision."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    dataset_id: DatasetId
    project: str
    revision: Revision
    revision_digest: Digest
    job_id: str
    source_kind: EventRecordingKind = "nwb"
    artifact: DatasetApproval
