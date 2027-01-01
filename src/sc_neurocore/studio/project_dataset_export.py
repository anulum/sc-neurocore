# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — supervised export of approved DVS datasets

"""Recheck actor custody and publish the exact verified event table with source approval."""

from abc import abstractmethod
import os
import stat
from hashlib import sha256
from collections.abc import Callable, Mapping
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import IO, Protocol, cast
from zipfile import BadZipFile, ZipFile
from zlib import error as DeflateError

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
from sc_neurocore.studio.project_dataset_record import DatasetApproval, DatasetBlobRef


class _ExportFactory(Protocol):
    @abstractmethod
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
    @abstractmethod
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
        with TemporaryDirectory(prefix="dataset-export-", dir=context.scratch_directory()) as name:
            work = Path(name)
            archive = work / DATASET_EXPORT_ARTIFACT
            result = _export(context, task, work, archive)
            context.check_cancelled()
            archive.replace(destination)
    except (ImportError, KeyError, OSError, ValueError, BadZipFile, DeflateError) as error:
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
    expected = inventory_dataset_evidence(evidence, roots, decoded_limit, context.check_cancelled)
    require_provider_target(DatasetBlobRef.model_validate(result["target"]), expected, roots[0])
    archive_recording(
        evidence,
        archive,
        task.max_bytes,
        context.check_cancelled,
        roots=roots,
        compressed=True,
        max_uncompressed_bytes=decoded_limit,
    )
    verify_dataset_archive(archive, expected, context.check_cancelled)
    return result


def _fingerprint(
    stream: IO[bytes], limit: int, checkpoint: Callable[[], None]
) -> tuple[int, bytes]:
    """Hash a nonempty dataset member in chunks within the remaining decoded budget."""
    digest = sha256()
    size = 0
    while chunk := stream.read(65536):
        checkpoint()
        size += len(chunk)
        if size > limit:
            raise ValueError("Dataset evidence exceeds its decoded byte budget")
        digest.update(chunk)
    if not size:
        raise ValueError("Empty dataset evidence member")
    return size, digest.digest()


def require_provider_target(
    target: DatasetBlobRef, inventory: Mapping[str, tuple[int, bytes]], recording: str
) -> None:
    """Require the exported recording to be the exact raw bytes the provider declared.

    Parameters
    ----------
    target : DatasetBlobRef
        The provider's declaration of the recording it wrote.
    inventory : Mapping[str, tuple[int, bytes]]
        Length and SHA-256 digest of each evidence member, from
        :func:`inventory_dataset_evidence`.
    recording : str
        Relative name of the recording member in ``inventory``.

    Raises
    ------
    ValueError
        The declaration is not over raw bytes, or its length or digest differs from
        the recording that was written.
    """
    length, digest = inventory[recording]
    if (
        target.digest_basis != "raw_bytes"
        or int(target.byte_length) != length
        or target.digest != "sha256:" + digest.hex()
    ):
        raise ValueError("Recording differs from provider target")


def inventory_dataset_evidence(
    evidence: Path, roots: tuple[str, ...], limit: int, checkpoint: Callable[[], None]
) -> dict[str, tuple[int, bytes]]:
    """Bind each provider output by relative name, length and content before packaging.

    Parameters
    ----------
    evidence : Path
        Directory holding exactly the export's evidence roots.
    roots : tuple[str, ...]
        The expected top-level names. A name starting with ``recording.`` is one
        regular file; every other root is a directory of regular files.
    limit : int
        Decoded byte budget shared by every member.
    checkpoint : Callable[[], None]
        Called between reads; it raises to cancel the inventory.

    Returns
    -------
    dict[str, tuple[int, bytes]]
        Length and SHA-256 digest of every member, keyed by its relative POSIX path.

    Raises
    ------
    ValueError
        The evidence is a link or holds other roots, a root has the wrong kind, a
        member is not a regular file or is empty, a directory root has no member, or
        the members exceed ``limit``.
    """
    expected: dict[str, tuple[int, bytes]] = {}
    checkpoint()
    if evidence.is_symlink() or {path.name for path in evidence.iterdir()} != set(roots):
        raise ValueError("Unexpected dataset evidence roots")
    for root in roots:
        start = len(expected)
        top = evidence / root
        if top.is_dir() == root.startswith("recording."):
            raise ValueError("Invalid dataset evidence layout")
        pending = [top]
        while pending:
            checkpoint()
            path = pending.pop()
            mode = path.lstat().st_mode
            if stat.S_ISDIR(mode):
                pending.extend(path.iterdir())
                continue
            if not stat.S_ISREG(mode):
                raise ValueError("Expected a regular dataset evidence member")
            with path.open("rb") as stream:
                entry = _fingerprint(stream, limit, checkpoint)
            limit -= entry[0]
            expected[path.relative_to(evidence).as_posix()] = entry
        if len(expected) == start:
            raise ValueError("Missing dataset evidence members")
    return expected


def verify_dataset_archive(
    archive: Path, expected: Mapping[str, tuple[int, bytes]], checkpoint: Callable[[], None]
) -> None:
    """Reopen the closed ZIP and compare every member before replacing the job output.

    Parameters
    ----------
    archive : Path
        The closed dataset ZIP.
    expected : Mapping[str, tuple[int, bytes]]
        Length and SHA-256 digest of each member, from :func:`inventory_dataset_evidence`.
    checkpoint : Callable[[], None]
        Called between members; it raises to cancel the verification.

    Raises
    ------
    ValueError
        The member names or their count differ, or a member's length or content
        differs from ``expected``.

    Notes
    -----
    A called function raises ``zipfile.BadZipFile``: the archive is not a readable ZIP.
    """
    checkpoint()
    with ZipFile(archive) as package:
        if len(package.infolist()) != len(expected) or set(package.namelist()) != expected.keys():
            raise ValueError("Dataset archive member list changed")
        for item in package.infolist():
            checkpoint()
            entry = expected[item.filename]
            if item.file_size != entry[0]:
                raise ValueError("Dataset archive member length changed")
            with package.open(item) as stream:
                if _fingerprint(stream, entry[0], checkpoint) != entry:
                    raise ValueError("Dataset archive member content changed")
