# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — supervised export of approved DVS datasets

"""Recheck actor custody and publish the exact verified event table with source approval."""

import os
from collections.abc import Callable, Mapping
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Protocol, cast

from sc_neurocore.studio.platform.jobs_context import StudioJobContext
from sc_neurocore.studio.platform.jobs_models import StudioJobRefused
from sc_neurocore.studio.platform.recording_archive import archive_recording
from sc_neurocore.studio.platform.storage_dataset_approval_configuration import (
    approval_from_environment,
)
from sc_neurocore.studio.platform.storage_spike_log_worker_configuration import (
    authority_from_environment,
    stage_spike_log_evidence,
)
from sc_neurocore.studio.project_dataset_approval import approved_datasets_available
from sc_neurocore.studio.project_dataset_export_request import (
    DATASET_EXPORT_ACTION,
    DATASET_EXPORT_ARTIFACT,
    DatasetExportFormat,
    DatasetExportTask,
)
from sc_neurocore.studio.project_dataset_record import DatasetApproval


class _ExportFactory(Protocol):
    def __call__(
        self,
        catalogue: Path,
        catalogue_digest: str,
        conversion_digest: str,
        inventory_digest: str,
        target_digest: str,
        native_authority: Path,
    ) -> object:
        """Select one approved conversion and its native authority."""


class _ExportOperation(Protocol):
    def __call__(
        self,
        selected: object,
        destination: Path,
        *,
        scratch: Path,
        maximum_bytes: int,
        maximum_evidence_bytes: int,
        checkpoint: Callable[[], None],
        format: DatasetExportFormat,
    ) -> dict[str, object]:
        """Write the selected conversion's verified export evidence."""


def dataset_export_available() -> bool:
    """Advertise the optional export implementation and operator-selected inputs."""
    if not approved_datasets_available():
        return False
    try:
        module = import_module("spike_format_bridge.approved_dvs_export")
        authority_from_environment(os.environ)
        approval_from_environment(os.environ)
    except (ImportError, KeyError, OSError, ValueError):
        return False
    return callable(getattr(module, "ApprovedDvsExport", None)) and callable(
        getattr(module, "export_approved_dvs", None)
    )


def run_dataset_export(
    context: StudioJobContext, payload: Mapping[str, object]
) -> dict[str, object]:
    """Verify and export one immutable dataset under the supervised recording budget."""
    task = DatasetExportTask.model_validate(dict(payload))
    try:
        context.check_cancelled()
        destination = context.recording_output_path(DATASET_EXPORT_ARTIFACT)
        with TemporaryDirectory(prefix="dataset-export-", dir=destination.parent) as name:
            work = Path(name)
            archive = work / DATASET_EXPORT_ARTIFACT
            result = _export(context, task, work, archive)
            context.check_cancelled()
            archive.replace(destination)
    except (ImportError, KeyError, OSError, ValueError) as error:
        raise StudioJobRefused("The selected signed DVS dataset could not be exported.") from error
    context.check_cancelled()
    artifact = context.publish_recording_output(DATASET_EXPORT_ARTIFACT, max_bytes=task.max_bytes)
    return {
        "schema_version": "studio.recording.result.v1",
        "action": DATASET_EXPORT_ACTION,
        "verified": True,
        "artifact_bytes": artifact.size_bytes,
        "artifact_sha256": artifact.sha256,
        "dataset_id": task.dataset_id,
        "revision": task.revision,
        "revision_digest": task.revision_digest,
        "format": task.format,
        "export": result,
    }


def _export(
    context: StudioJobContext,
    task: DatasetExportTask,
    work: Path,
    archive: Path,
) -> dict[str, object]:
    """Consume the selected native authority in the private export workspace."""
    module = import_module("spike_format_bridge.approved_dvs_export")
    choose = cast(_ExportFactory, module.ApprovedDvsExport)
    export = cast(_ExportOperation, module.export_approved_dvs)
    catalogue = approval_from_environment(os.environ)
    approval = task.approval
    evidence_limit = 2 * task.max_bytes
    with stage_spike_log_evidence(
        authority_from_environment(os.environ),
        raw_sha256=approval.source.digest[7:],
        scratch=work,
    ) as authority:
        selected = choose(
            catalogue.root,
            "sha256:" + catalogue.catalogue_sha256,
            approval.conversion.digest,
            approval.inventory.digest,
            approval.target.digest,
            authority,
        )
        evidence = work / "evidence"
        result = export(
            selected,
            evidence,
            scratch=work,
            maximum_bytes=task.max_bytes,
            maximum_evidence_bytes=evidence_limit,
            checkpoint=context.check_cancelled,
            format=task.format,
        )
        if DatasetApproval.model_validate(result.pop("source_approval")) != approval:
            raise ValueError("The source approval has changed.")
    roots: tuple[str, ...] = (f"recording.{task.format}", "conversion", "source-approval")
    decoded_limit = 2 * task.max_bytes + evidence_limit
    if task.format != "npz":
        roots += ("native-conversion",)
        decoded_limit += evidence_limit
    archive_recording(
        evidence,
        archive,
        task.max_bytes,
        context.check_cancelled,
        roots=roots,
        compressed=True,
        max_uncompressed_bytes=decoded_limit,
    )
    return result
