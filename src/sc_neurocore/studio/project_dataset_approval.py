# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — project dataset approval

"""Join an actor-owned recording job to the approved signature and project revision."""

from abc import abstractmethod
import os
from importlib import import_module
from pathlib import Path
from re import fullmatch
from typing import Protocol, cast

from sc_neurocore.studio.platform.jobs_models import StudioJobRecord
from sc_neurocore.studio.platform.recording_artifact import (
    recording_artifact_for,
    recording_job_limit,
)
from sc_neurocore.studio.platform.storage_dataset_approval_configuration import (
    DIGEST_ENV,
    ROOT_ENV,
)
from sc_neurocore.studio.project_dataset_record import (
    DatasetApproval,
    DatasetBlobRef,
    ProjectDataset,
)
from sc_neurocore.studio.recording_request import is_event_recording_kind
from sc_neurocore.studio.workspace_datasets import project_dataset_stage, publish_project_dataset


class DatasetApprovalUnavailable(ValueError):
    """No signed conversion approval is configured for this Studio installation."""


class _CatalogueStage(Protocol):
    """Stage and verify the optional Bridge catalogue entry in private storage."""

    @abstractmethod
    def __call__(
        self,
        root: Path,
        *,
        catalogue_digest: str,
        conversion_digest: str,
        destination: Path,
        max_bytes: int,
    ) -> dict[str, object]:
        """Return the Bridge's authenticated conversion receipt."""


def _stage_function() -> _CatalogueStage:
    """Require the installed Bridge catalogue implementation."""
    try:
        module = import_module("spike_format_bridge.bundle_catalogue")
    except (ImportError, OSError) as error:
        raise DatasetApprovalUnavailable("The signed dataset verifier is unavailable.") from error
    function = getattr(module, "stage_approved_conversion", None)
    if not callable(function):
        raise DatasetApprovalUnavailable("The signed dataset verifier is unavailable.")
    return cast(_CatalogueStage, function)


def approved_datasets_available() -> bool:
    """Advertise dataset attachment only with an optional verifier and configured selection."""
    if not os.environ.get(ROOT_ENV) or not fullmatch(
        r"[0-9a-f]{64}", os.environ.get(DIGEST_ENV, "")
    ):
        return False
    try:
        _stage_function()
    except DatasetApprovalUnavailable:
        return False
    return True


def attach_recording_dataset(
    project: str,
    revision: int,
    *,
    actor: str,
    is_admin: bool,
    job: StudioJobRecord,
    project_id: str | None = None,
) -> ProjectDataset:
    """Attach only a completed owned import whose exact approved signature verifies.

    Parameters
    ----------
    project : str
        Workspace name.
    revision : int
        Revision that must be the current one.
    actor : str
        Authenticated principal checked against the workspace and the recording.
    is_admin : bool
        Whether the caller holds administrative privilege.
    job : StudioJobRecord
        The completed import of an event recording.
    project_id : str | None, default=None
        The project that the caller opened; None takes whatever has the name now. It is
        judged first, whatever else speaks against the request.

    Returns
    -------
    ProjectDataset
        The stored record.

    Raises
    ------
    KeyError
        The workspace or the recording does not exist or is not accessible to ``actor``.
    StudioJobArtifactRefused
        The import has not completed, or its recording differs from its receipt.
    WorkspaceReplaced
        The name does not hold the project ``project_id`` any more.
    WorkspaceConflict
        ``revision`` is not the current one.
    DatasetApprovalUnavailable
        This installation has no verifier or no selected catalogue.
    ValueError
        The job is no such import, or its signature does not verify.
    """
    with project_dataset_stage(
        project, revision, actor=actor, is_admin=is_admin, project_id=project_id
    ) as stage:
        recording_artifact_for(job, actor)
        limit = recording_job_limit(job)
        result = job.result
        kind = None if result is None else result.get("source_kind")
        if (
            limit is None
            or result is None
            or not is_event_recording_kind(kind)
            or result.get("action") != "import"
            or not isinstance(converted := result.get(kind), dict)
        ):
            raise ValueError("Dataset attachment requires a completed event recording import.")
        conversion = DatasetBlobRef.model_validate(converted.get("conversion"))
        target = DatasetBlobRef.model_validate(converted.get("recording"))
        source_sha256 = job.admission.get("recording_source_sha256")
        root = os.environ.get(ROOT_ENV)
        pin = os.environ.get(DIGEST_ENV, "")
        if not root or not fullmatch(r"[0-9a-f]{64}", pin):
            raise DatasetApprovalUnavailable("Signed dataset approvals are not configured.")
        function = _stage_function()
        receipt = function(
            Path(root),
            catalogue_digest="sha256:" + pin,
            conversion_digest=conversion.digest,
            destination=stage.directory / "bundle",
            max_bytes=limit,
        )
        approval = DatasetApproval.model_validate(receipt)
        if (
            approval.conversion != conversion
            or approval.target != target
            or approval.source.digest_basis != "raw_bytes"
            or int(approval.source.byte_length) != result.get("source_bytes")
            or (
                (kind != "nwb" or source_sha256 is not None)
                and approval.source.digest[7:] != source_sha256
            )
            or approval.verdict != "lossless-verified"
        ):
            raise ValueError("The signed conversion does not match the admitted recording.")
        return publish_project_dataset(
            project,
            revision,
            actor=actor,
            is_admin=is_admin,
            job_id=job.job_id,
            source_kind=kind,
            approval=approval,
            stage=stage,
        )
