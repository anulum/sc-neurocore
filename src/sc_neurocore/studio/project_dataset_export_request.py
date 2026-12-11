# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — signed dataset export request

"""Validate the exact actor-owned revision and recording selected for DVS export."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator
from typing_extensions import Self

from sc_neurocore.studio.project_dataset_record import DatasetApproval, DatasetId, Digest, Revision

DATASET_EXPORT_ROUTE = "/api/project/{name}/datasets/{dataset_id}/export"
DATASET_EXPORT_NAMED_TASK = "dataset.export"
DATASET_EXPORT_TASK_PATH = "sc_neurocore.studio.project_dataset_export:run_dataset_export"
DATASET_EXPORT_ACTION = "dataset_export"
DATASET_EXPORT_ARTIFACT = "recording.dvs-export.zip"
DatasetExportFormat = Literal["npz", "npy", "csv"]


class DatasetExportRequest(BaseModel):
    """Select the immutable saved dataset revision and supported export format."""

    model_config = ConfigDict(extra="forbid", strict=True)

    expected_revision: Revision
    format: DatasetExportFormat


class DatasetExportTask(BaseModel):
    """Select the actor, project revision, proof and recording bound by admission."""

    model_config = ConfigDict(extra="forbid", strict=True)

    actor: Annotated[str, Field(min_length=1, max_length=256)]
    project: Annotated[str, Field(min_length=1, max_length=256)]
    dataset_id: DatasetId
    revision: Revision
    revision_digest: Digest
    approval: DatasetApproval
    max_bytes: Annotated[int, Field(gt=0, le=1 << 30)]
    format: DatasetExportFormat

    @model_validator(mode="after")
    def require_approved_input(self) -> Self:
        """Require an eligible exact recording within the admitted byte ceiling."""
        if (
            self.approval.verdict != "lossless-verified"
            or self.approval.source.digest_basis != "raw_bytes"
            or self.approval.target.digest_basis != "raw_bytes"
            or not 0 < int(self.approval.target.byte_length) <= self.max_bytes
        ):
            raise ValueError(
                "Dataset export requires an approved exact recording within its budget."
            )
        return self

    def admission(self) -> dict[str, object]:
        """Bind the approved physical recording to the job's recording budget."""
        return {
            "recording_action": DATASET_EXPORT_ACTION,
            "recording_export_format": self.format,
            "recording_max_bytes": self.max_bytes,
            "recording_source_sha256": self.approval.target.digest[7:],
        }
