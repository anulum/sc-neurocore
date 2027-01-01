# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - Studio audit quarantine archive contracts

"""Audit quarantine archive contracts for SC-NeuroCore Studio."""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Literal, TypeAlias, cast

from sc_neurocore.studio.platform.jobs import StudioJobContext, StudioJobRecord
from sc_neurocore.studio.platform.jobs_models import StudioJobPurgePending, StudioJobRefused
from sc_neurocore.studio.platform.policy import AUDIT_QUARANTINE_EXPORT_SCHEMA_VERSION

STUDIO_AUDIT_QUARANTINE_ARCHIVE_SCHEMA_VERSION = "studio.audit-quarantine-archive.v1"
STUDIO_AUDIT_QUARANTINE_ARCHIVE_VALIDATION_SCHEMA_VERSION = (
    "studio.audit-quarantine-archive.validation.v1"
)
STUDIO_AUDIT_QUARANTINE_ARCHIVE_RETENTION_SCHEMA_VERSION = (
    "studio.audit-quarantine-archive.retention.v1"
)
STUDIO_AUDIT_QUARANTINE_ARCHIVE_RESTORE_SCHEMA_VERSION = (
    "studio.audit-quarantine-archive.restore.v1"
)
STUDIO_AUDIT_QUARANTINE_ARCHIVE_PURGE_SCHEMA_VERSION = "studio.audit-quarantine-archive.purge.v1"
STUDIO_AUDIT_QUARANTINE_ARCHIVE_OWNER = "studio-audit-quarantine"
STUDIO_AUDIT_QUARANTINE_RESTORE_OWNER = "studio-audit-quarantine-restore"
STUDIO_AUDIT_QUARANTINE_ARCHIVE_KIND = "evidence"
UTC = timezone.utc

_LOGGER = logging.getLogger(__name__)

JsonScalar: TypeAlias = str | int | float | bool | None
JsonValue: TypeAlias = JsonScalar | list["JsonValue"] | dict[str, "JsonValue"]


@dataclass(frozen=True, slots=True)
class StudioAuditQuarantineArchiveResult:
    """Path-free result returned after writing a quarantine archive.

    Attributes
    ----------
    archive_id : str
        Stable archive identifier derived from the evidence job ID.
    manifest : dict[str, JsonValue]
        JSON manifest describing the archive artifacts written by the job.
    summary : dict[str, JsonValue]
        Path-free aggregate counts for operator review.
    artifact_paths : tuple[str, ...]
        Archive-relative artifact paths written through the Studio job context.
    """

    archive_id: str
    manifest: dict[str, JsonValue]
    summary: dict[str, JsonValue]
    artifact_paths: tuple[str, ...]

    def to_public_dict(self) -> dict[str, JsonValue]:
        """Return the path-free quarantine archive result."""
        return {
            "archive_id": self.archive_id,
            "artifact_paths": list(self.artifact_paths),
            "manifest": self.manifest,
            "schema_version": STUDIO_AUDIT_QUARANTINE_ARCHIVE_SCHEMA_VERSION,
            "summary": self.summary,
        }


@dataclass(frozen=True, slots=True)
class StudioAuditQuarantineArchiveValidation:
    """Path-free validation result for one quarantine archive import candidate.

    Attributes
    ----------
    valid : bool
        Whether the supplied archive and optional manifest satisfy the import
        contract.
    archive_id : str | None
        Archive identifier when it can be read safely.
    summary : dict[str, JsonValue] | None
        Recomputed path-free summary for a valid archive candidate.
    errors : tuple[str, ...]
        Stable validation error codes for operator remediation.
    warnings : tuple[str, ...], default=()
        Stable validation warning codes for non-blocking operator review.
    schema_version : str, default=STUDIO_AUDIT_QUARANTINE_ARCHIVE_VALIDATION_SCHEMA_VERSION
        Name and version of this form.
    """

    valid: bool
    archive_id: str | None
    summary: dict[str, JsonValue] | None
    errors: tuple[str, ...]
    warnings: tuple[str, ...] = ()
    schema_version: str = STUDIO_AUDIT_QUARANTINE_ARCHIVE_VALIDATION_SCHEMA_VERSION

    def to_public_dict(self) -> dict[str, JsonValue]:
        """Return the path-free validation result."""
        return {
            "archive_id": self.archive_id,
            "errors": list(self.errors),
            "schema_version": self.schema_version,
            "summary": self.summary,
            "valid": self.valid,
            "warnings": list(self.warnings),
        }


@dataclass(frozen=True, slots=True)
class StudioAuditQuarantineArchiveRetentionEntry:
    """Path-free retention disposition for one quarantine archive job.

    Attributes
    ----------
    archive_id : str
        Stable archive identifier returned by the archive job.
    job_id : str
        Studio job identifier that owns the archive artifacts.
    created_at_utc : str
        Job creation timestamp from the job manager record.
    finished_at_utc : str | None
        Terminal job timestamp when available.
    event_count : int
        Number of quarantined audit rows captured in the archive.
    retained_event_count : int
        Number of retained audit rows visible to the source quarantine export.
    artifact_paths : tuple[str, ...]
        Path-free artifact identifiers declared by the archive job.
    disposition : str
        Operator retention decision for this archive.
    summary : dict[str, JsonValue]
        Archive summary copied from the validated job result.
    """

    archive_id: str
    job_id: str
    created_at_utc: str
    finished_at_utc: str | None
    event_count: int
    retained_event_count: int
    artifact_paths: tuple[str, ...]
    disposition: str
    summary: dict[str, JsonValue]

    def to_public_dict(self) -> dict[str, JsonValue]:
        """Return this retention entry as a path-free JSON object."""
        return {
            "archive_id": self.archive_id,
            "artifact_paths": list(self.artifact_paths),
            "created_at_utc": self.created_at_utc,
            "disposition": self.disposition,
            "event_count": self.event_count,
            "finished_at_utc": self.finished_at_utc,
            "job_id": self.job_id,
            "retained_event_count": self.retained_event_count,
            "summary": self.summary,
        }


@dataclass(frozen=True, slots=True)
class StudioAuditQuarantineArchiveRetentionPlan:
    """Path-free retention inventory for quarantine archive jobs.

    Attributes
    ----------
    entries : tuple[StudioAuditQuarantineArchiveRetentionEntry, ...]
        Archive job entries sorted newest first.
    retain_latest : int
        Number of newest archives marked for retention.
    skipped_record_count : int
        Number of archive-owner job records that were incomplete or malformed.
    schema_version : str, default=STUDIO_AUDIT_QUARANTINE_ARCHIVE_RETENTION_SCHEMA_VERSION
        Name and version of this form.
    """

    entries: tuple[StudioAuditQuarantineArchiveRetentionEntry, ...]
    retain_latest: int
    skipped_record_count: int
    schema_version: str = STUDIO_AUDIT_QUARANTINE_ARCHIVE_RETENTION_SCHEMA_VERSION

    def to_public_dict(self) -> dict[str, JsonValue]:
        """Return the path-free retention plan for operator APIs."""
        prune_candidate_count = sum(
            entry.disposition == "prune_candidate" for entry in self.entries
        )
        retain_count = sum(entry.disposition == "retain" for entry in self.entries)
        return {
            "archive_count": len(self.entries),
            "entries": [entry.to_public_dict() for entry in self.entries],
            "prune_candidate_count": prune_candidate_count,
            "retain_count": retain_count,
            "retain_latest": self.retain_latest,
            "schema_version": self.schema_version,
            "skipped_record_count": self.skipped_record_count,
        }


@dataclass(frozen=True, slots=True)
class StudioAuditQuarantineArchiveRestoreResult:
    """Path-free result returned after materializing a restore artifact.

    Attributes
    ----------
    archive_id : str
        Validated archive identifier restored into job artifacts.
    manifest : dict[str, JsonValue]
        JSON manifest describing the restore artifacts written by the job.
    summary : dict[str, JsonValue]
        Path-free aggregate counts for operator review.
    artifact_paths : tuple[str, ...]
        Restore-relative artifact paths written through the Studio job context.
    """

    archive_id: str
    manifest: dict[str, JsonValue]
    summary: dict[str, JsonValue]
    artifact_paths: tuple[str, ...]

    def to_public_dict(self) -> dict[str, JsonValue]:
        """Return the path-free quarantine archive restore result."""
        return {
            "archive_id": self.archive_id,
            "artifact_paths": list(self.artifact_paths),
            "manifest": self.manifest,
            "schema_version": STUDIO_AUDIT_QUARANTINE_ARCHIVE_RESTORE_SCHEMA_VERSION,
            "summary": self.summary,
        }


@dataclass(frozen=True, slots=True)
class StudioAuditQuarantineArchiveNotPurged:
    """An archive that a purge was asked to remove and left alone.

    Attributes
    ----------
    job_id : str
        Studio job identifier of the archive.
    reason : Literal["retained", "missing", "refused", "failed", "not_tried"]
        The archive is among the newest that are kept, there is no such archive,
        the job service refused to remove it, its removal began and did not finish,
        or the purge had stopped at such an archive before it came to this one.
    message : str
        The reason as a sentence.
    """

    job_id: str
    reason: Literal["retained", "missing", "refused", "failed", "not_tried"]
    message: str

    def to_public_dict(self) -> dict[str, JsonValue]:
        """Return the archive and the reason as a path-free JSON object."""
        return {"job_id": self.job_id, "message": self.message, "reason": self.reason}


@dataclass(frozen=True, slots=True)
class StudioAuditQuarantineArchivePurgeResult:
    """Path-free result returned after purging archive prune candidates.

    Attributes
    ----------
    purged_entries : tuple[StudioAuditQuarantineArchiveRetentionEntry, ...]
        Archive entries removed from the Studio job manager.
    retained_entries : tuple[StudioAuditQuarantineArchiveRetentionEntry, ...]
        Archive entries kept according to the retention policy.
    skipped_record_count : int
        Number of archive-owner job records that were incomplete or malformed.
    retain_latest : int
        Number of newest valid archives retained before purging older entries.
    schema_version : str, default=STUDIO_AUDIT_QUARANTINE_ARCHIVE_PURGE_SCHEMA_VERSION
        Name and version of this form.
    not_purged : tuple[StudioAuditQuarantineArchiveNotPurged, ...], default=()
        Archives the purge should have removed and did not, each with its reason.
    """

    purged_entries: tuple[StudioAuditQuarantineArchiveRetentionEntry, ...]
    retained_entries: tuple[StudioAuditQuarantineArchiveRetentionEntry, ...]
    skipped_record_count: int
    retain_latest: int
    schema_version: str = STUDIO_AUDIT_QUARANTINE_ARCHIVE_PURGE_SCHEMA_VERSION
    not_purged: tuple[StudioAuditQuarantineArchiveNotPurged, ...] = ()

    def to_public_dict(self) -> dict[str, JsonValue]:
        """Return the path-free purge result for operator APIs."""
        return {
            "not_purged": [archive.to_public_dict() for archive in self.not_purged],
            "purged_archive_count": len(self.purged_entries),
            "purged_entries": [entry.to_public_dict() for entry in self.purged_entries],
            "retained_archive_count": len(self.retained_entries),
            "retained_entries": [entry.to_public_dict() for entry in self.retained_entries],
            "retain_latest": self.retain_latest,
            "schema_version": self.schema_version,
            "skipped_record_count": self.skipped_record_count,
        }


def write_studio_audit_quarantine_archive(
    context: StudioJobContext,
    *,
    quarantine_export: Mapping[str, object],
    clock: Callable[[], datetime] | None = None,
) -> StudioAuditQuarantineArchiveResult:
    """Write quarantined audit evidence into a confined Studio job archive.

    Parameters
    ----------
    context : StudioJobContext
        Studio job context that owns the archive artifacts and enforces path
        confinement, byte ceilings, and SHA-256 manifests.
    quarantine_export : Mapping[str, object]
        Path-free payload returned by ``JsonlAuditSink.export_quarantine``.
    clock : Callable[[], datetime] | None, default=None
        Optional UTC clock for deterministic tests.

    Returns
    -------
    StudioAuditQuarantineArchiveResult
        Path-free manifest and artifact list for the generated archive.

    Notes
    -----
    A called function raises ``ValueError`` if the export payload is malformed or not the quarantine
    export schema.
    """
    now = (clock or _utc_now)().astimezone(UTC).replace(microsecond=0)
    archive_id = f"saqa_{context.job_id}"
    export_payload = _audit_quarantine_export_payload(quarantine_export)
    summary = _audit_quarantine_archive_summary(export_payload)
    written_paths: list[str] = []
    archive_payload: dict[str, JsonValue] = {
        "archive_id": archive_id,
        "archived_at_utc": now.isoformat().replace("+00:00", "Z"),
        "quarantine_export": export_payload,
        "schema_version": STUDIO_AUDIT_QUARANTINE_ARCHIVE_SCHEMA_VERSION,
        "summary": summary,
    }
    archive_entry = _write_json_entry(
        context,
        written_paths,
        "audit_quarantine_archive",
        "evidence/audit-quarantine/archive.json",
        archive_payload,
    )
    manifest: dict[str, JsonValue] = {
        "archive_id": archive_id,
        "artifact_count": 1,
        "created_at_utc": now.isoformat().replace("+00:00", "Z"),
        "entries": [archive_entry],
        "schema_version": STUDIO_AUDIT_QUARANTINE_ARCHIVE_SCHEMA_VERSION,
        "summary": summary,
    }
    manifest_entry = _write_json_entry(
        context,
        written_paths,
        "manifest",
        "evidence/audit-quarantine/manifest.json",
        manifest,
    )
    manifest["manifest_artifact"] = manifest_entry
    return StudioAuditQuarantineArchiveResult(
        archive_id=archive_id,
        manifest=manifest,
        summary=summary,
        artifact_paths=tuple(written_paths),
    )


def validate_studio_audit_quarantine_archive(
    archive_payload: Mapping[str, object],
    *,
    manifest_payload: Mapping[str, object] | None = None,
) -> StudioAuditQuarantineArchiveValidation:
    """Validate one quarantine archive before import or restore handling.

    Parameters
    ----------
    archive_payload : Mapping[str, object]
        Candidate archive JSON object, normally loaded from
        ``evidence/audit-quarantine/archive.json``.
    manifest_payload : Mapping[str, object] | None, default=None
        Optional candidate manifest JSON object, normally loaded from
        ``evidence/audit-quarantine/manifest.json``.

    Returns
    -------
    StudioAuditQuarantineArchiveValidation
        Path-free validation verdict with stable error codes.
    """
    try:
        archive = _audit_quarantine_archive_payload(archive_payload)
        summary = cast(dict[str, JsonValue], archive["summary"])
        archive_id = cast(str, archive["archive_id"])
        recomputed_summary = _audit_quarantine_archive_summary(
            cast(Mapping[str, JsonValue], archive["quarantine_export"])
        )
    except ValueError as exc:
        return _invalid_archive_result(None, str(exc))

    errors: list[str] = []
    if summary != recomputed_summary:
        errors.append("archive_summary_mismatch")
    if manifest_payload is not None:
        errors.extend(
            _manifest_validation_errors(
                manifest_payload,
                archive_id=archive_id,
                expected_summary=recomputed_summary,
            )
        )
    return StudioAuditQuarantineArchiveValidation(
        valid=not errors,
        archive_id=archive_id,
        summary=recomputed_summary,
        errors=tuple(errors),
    )


def build_studio_audit_quarantine_archive_retention_plan(
    records: Sequence[StudioJobRecord],
    *,
    retain_latest: int = 10,
) -> StudioAuditQuarantineArchiveRetentionPlan:
    """Build a non-destructive retention plan for quarantine archive jobs.

    Parameters
    ----------
    records : Sequence[StudioJobRecord]
        Studio job records from the local job manager.
    retain_latest : int, default=10
        Number of newest valid quarantine archives that should be retained.

    Returns
    -------
    StudioAuditQuarantineArchiveRetentionPlan
        Path-free inventory marking older valid archives as prune candidates.

    Raises
    ------
    ValueError
        If ``retain_latest`` is not positive.
    """
    if retain_latest <= 0:
        raise ValueError("archive_retention_retain_latest_invalid")
    valid_entries: list[StudioAuditQuarantineArchiveRetentionEntry] = []
    skipped_record_count = 0
    for record in records:
        if not _is_quarantine_archive_record(record):
            continue
        entry = _retention_entry_from_record(record)
        if entry is None:
            skipped_record_count += 1
            continue
        valid_entries.append(entry)
    indexed_entries = tuple(enumerate(valid_entries))
    sorted_entries = tuple(
        entry
        for _index, entry in sorted(
            indexed_entries,
            key=lambda indexed_entry: (
                indexed_entry[1].finished_at_utc or "",
                indexed_entry[1].created_at_utc,
                indexed_entry[0],
            ),
            reverse=True,
        )
    )
    planned_entries = tuple(
        StudioAuditQuarantineArchiveRetentionEntry(
            archive_id=entry.archive_id,
            job_id=entry.job_id,
            created_at_utc=entry.created_at_utc,
            finished_at_utc=entry.finished_at_utc,
            event_count=entry.event_count,
            retained_event_count=entry.retained_event_count,
            artifact_paths=entry.artifact_paths,
            disposition="retain" if index < retain_latest else "prune_candidate",
            summary=entry.summary,
        )
        for index, entry in enumerate(sorted_entries)
    )
    return StudioAuditQuarantineArchiveRetentionPlan(
        entries=planned_entries,
        retain_latest=retain_latest,
        skipped_record_count=skipped_record_count,
    )


def write_studio_audit_quarantine_restore(
    context: StudioJobContext,
    *,
    archive_payload: Mapping[str, object],
    manifest_payload: Mapping[str, object] | None = None,
    clock: Callable[[], datetime] | None = None,
) -> StudioAuditQuarantineArchiveRestoreResult:
    """Materialize validated quarantine archive rows into restore artifacts.

    Parameters
    ----------
    context : StudioJobContext
        Studio job context that owns the restore artifacts and enforces path
        confinement, byte ceilings, and SHA-256 manifests.
    archive_payload : Mapping[str, object]
        Candidate archive JSON object from
        ``evidence/audit-quarantine/archive.json``.
    manifest_payload : Mapping[str, object] | None, default=None
        Optional companion manifest JSON object from
        ``evidence/audit-quarantine/manifest.json``.
    clock : Callable[[], datetime] | None, default=None
        Optional UTC clock for deterministic tests.

    Returns
    -------
    StudioAuditQuarantineArchiveRestoreResult
        Path-free restore manifest and artifact list.

    Raises
    ------
    ValueError
        If archive validation fails before restore materialization.
    """
    validation = validate_studio_audit_quarantine_archive(
        archive_payload,
        manifest_payload=manifest_payload,
    )
    if not validation.valid or validation.archive_id is None or validation.summary is None:
        raise ValueError("archive_restore_validation_failed")
    archive = _audit_quarantine_archive_payload(archive_payload)
    export_payload = cast(Mapping[str, JsonValue], archive["quarantine_export"])
    event_rows = _restore_event_rows(export_payload)
    now = (clock or _utc_now)().astimezone(UTC).replace(microsecond=0)
    restored_at_utc = now.isoformat().replace("+00:00", "Z")
    written_paths: list[str] = []
    restore_entry = _write_jsonl_entry(
        context,
        written_paths,
        "audit_quarantine_restore_jsonl",
        "evidence/audit-quarantine/restore.jsonl",
        event_rows,
    )
    summary: dict[str, JsonValue] = {
        "archive_id": validation.archive_id,
        "event_count": len(event_rows),
        "quarantine_reason": validation.summary["quarantine_reason"],
        "reason_counts": validation.summary["reason_counts"],
        "restored_at_utc": restored_at_utc,
        "restore_artifact_count": 2,
        "retained_event_count": validation.summary["retained_event_count"],
        "source_schema_version": validation.summary["source_schema_version"],
        "truncated": validation.summary["truncated"],
    }
    manifest: dict[str, JsonValue] = {
        "archive_id": validation.archive_id,
        "artifact_count": 1,
        "created_at_utc": restored_at_utc,
        "entries": [restore_entry],
        "schema_version": STUDIO_AUDIT_QUARANTINE_ARCHIVE_RESTORE_SCHEMA_VERSION,
        "summary": summary,
    }
    manifest_entry = _write_json_entry(
        context,
        written_paths,
        "audit_quarantine_restore_manifest",
        "evidence/audit-quarantine/restore-manifest.json",
        manifest,
    )
    manifest["manifest_artifact"] = manifest_entry
    return StudioAuditQuarantineArchiveRestoreResult(
        archive_id=validation.archive_id,
        manifest=manifest,
        summary=summary,
        artifact_paths=tuple(written_paths),
    )


def purge_studio_audit_quarantine_archive_prune_candidates(
    records: Sequence[StudioJobRecord],
    *,
    purge_job: Callable[[str], StudioJobRecord],
    retain_latest: int = 10,
    reviewed_job_ids: Sequence[str] | None = None,
) -> StudioAuditQuarantineArchivePurgeResult:
    """Purge archive jobs marked as retention prune candidates.

    The plan is made anew from ``records``. An archive written since an operator
    reviewed the plan pushes an older one out of the newest ``retain_latest``, so
    a purge that follows a review names what was reviewed, and nothing else goes.

    Parameters
    ----------
    records : Sequence[StudioJobRecord]
        Studio job records from the local job manager before deletion.
    purge_job : Callable[[str], StudioJobRecord]
        Callable that performs the path-confined job purge for one job ID.
    retain_latest : int, default=10
        Number of newest valid quarantine archives to keep.
    reviewed_job_ids : Sequence[str] | None, default=None
        Job identifiers of the prune candidates that were reviewed. Without them
        every prune candidate is purged.

    Returns
    -------
    StudioAuditQuarantineArchivePurgeResult
        Path-free summary of purged and retained archive entries. An archive that
        is gone or that ``purge_job`` refuses to remove does not end the purge; it
        is named in ``not_purged``. A removal that began and did not finish ends the
        purge, and the archives that it had not come to are named there too. Such an
        archive is neither purged nor retained, because some of its files may be gone.

    Notes
    -----
    A called function raises ``ValueError`` if ``retain_latest`` is not positive.
    """
    retention_plan = build_studio_audit_quarantine_archive_retention_plan(
        records,
        retain_latest=retain_latest,
    )
    asked = {
        entry.job_id for entry in retention_plan.entries if entry.disposition == "prune_candidate"
    }
    unknown: set[str] = set()
    if reviewed_job_ids is not None:
        unknown = set(reviewed_job_ids) - {entry.job_id for entry in retention_plan.entries}
        asked = set(reviewed_job_ids) - unknown
    purged_entries: list[StudioAuditQuarantineArchiveRetentionEntry] = []
    retained_entries: list[StudioAuditQuarantineArchiveRetentionEntry] = []
    not_purged: list[StudioAuditQuarantineArchiveNotPurged] = []
    stopped = False
    left: StudioAuditQuarantineArchiveNotPurged | None
    for entry in retention_plan.entries:
        if entry.job_id not in asked:
            retained_entries.append(entry)
            continue
        if entry.disposition == "retain":
            left = StudioAuditQuarantineArchiveNotPurged(
                entry.job_id, "retained", f"It is among the newest {retain_latest} archives."
            )
        elif stopped:
            left = StudioAuditQuarantineArchiveNotPurged(
                entry.job_id, "not_tried", "The purge had stopped before it came to this archive."
            )
        else:
            left = _purge_archive(entry.job_id, purge_job)
        if left is None:
            purged_entries.append(entry)
            continue
        not_purged.append(left)
        if left.reason == "failed":
            stopped = True
        elif left.reason != "missing":
            retained_entries.append(entry)
    not_purged.extend(_missing_archive(job_id) for job_id in sorted(unknown))
    return StudioAuditQuarantineArchivePurgeResult(
        purged_entries=tuple(purged_entries),
        retained_entries=tuple(retained_entries),
        skipped_record_count=retention_plan.skipped_record_count,
        retain_latest=retain_latest,
        not_purged=tuple(not_purged),
    )


def _missing_archive(job_id: str) -> StudioAuditQuarantineArchiveNotPurged:
    """Name an archive that a purge was asked to remove and that does not exist."""
    return StudioAuditQuarantineArchiveNotPurged(job_id, "missing", "There is no such archive.")


def _purge_archive(
    job_id: str, purge_job: Callable[[str], StudioJobRecord]
) -> StudioAuditQuarantineArchiveNotPurged | None:
    """Remove one archive, or say why it was not removed.

    Archives that went before it are gone for good, so no error may take the answer that names
    them. The answer gives a fixed sentence for an error, because its text was not written for
    callers and can hold a path of the host. The log keeps the error itself.
    """
    try:
        purge_job(job_id)
    except KeyError:
        return _missing_archive(job_id)
    except StudioJobPurgePending:
        _LOGGER.exception("The purge stopped at the audit quarantine archive %s", job_id)
        return StudioAuditQuarantineArchiveNotPurged(
            job_id,
            "failed",
            "Its record is gone, but the removal of its files did not finish. "
            "The list of pending purges names it.",
        )
    except StudioJobRefused as refusal:
        return StudioAuditQuarantineArchiveNotPurged(job_id, "refused", str(refusal))
    except Exception as error:
        _LOGGER.exception("The purge stopped at the audit quarantine archive %s", job_id)
        if isinstance(error, ConnectionError):
            cause = "The storage service did not answer"
        elif isinstance(error, OSError) and error.errno is not None:
            cause = "The system refused a file operation"
        else:
            cause = "An unexpected error came up"
        return StudioAuditQuarantineArchiveNotPurged(
            job_id,
            "failed",
            f"{cause} during its removal, so it can be gone in whole or in part. "
            "The log of Studio has the error.",
        )
    return None


def _invalid_archive_result(
    archive_id: str | None,
    error_code: str,
) -> StudioAuditQuarantineArchiveValidation:
    return StudioAuditQuarantineArchiveValidation(
        valid=False,
        archive_id=archive_id,
        summary=None,
        errors=(error_code,),
    )


def _is_quarantine_archive_record(record: StudioJobRecord) -> bool:
    return (
        record.kind == STUDIO_AUDIT_QUARANTINE_ARCHIVE_KIND
        and record.owner == STUDIO_AUDIT_QUARANTINE_ARCHIVE_OWNER
    )


def _retention_entry_from_record(
    record: StudioJobRecord,
) -> StudioAuditQuarantineArchiveRetentionEntry | None:
    if record.status != "completed" or record.result is None:
        return None
    result = _json_object(record.result, "archive_job_result_invalid")
    if result.get("schema_version") != STUDIO_AUDIT_QUARANTINE_ARCHIVE_SCHEMA_VERSION:
        return None
    archive_id = result.get("archive_id")
    if not isinstance(archive_id, str) or not archive_id:
        return None
    summary_value = result.get("summary")
    if not isinstance(summary_value, Mapping):
        return None
    summary = _json_object(summary_value, "archive_summary_invalid")
    event_count = summary.get("event_count")
    retained_event_count = summary.get("retained_event_count")
    if not isinstance(event_count, int) or not isinstance(retained_event_count, int):
        return None
    artifact_paths = _artifact_paths(result.get("artifact_paths"))
    if artifact_paths is None:
        return None
    return StudioAuditQuarantineArchiveRetentionEntry(
        archive_id=archive_id,
        job_id=record.job_id,
        created_at_utc=record.created_at_utc,
        finished_at_utc=record.finished_at_utc,
        event_count=event_count,
        retained_event_count=retained_event_count,
        artifact_paths=artifact_paths,
        disposition="retain",
        summary=summary,
    )


def _artifact_paths(value: JsonValue | None) -> tuple[str, ...] | None:
    if not isinstance(value, list):
        return None
    paths: list[str] = []
    for item in value:
        if not isinstance(item, str) or not item:
            return None
        paths.append(item)
    return tuple(paths)


def _restore_event_rows(
    export_payload: Mapping[str, JsonValue],
) -> tuple[dict[str, JsonValue], ...]:
    events = cast(list[JsonValue], export_payload["events"])
    rows: list[dict[str, JsonValue]] = []
    for event in events:
        event_object = cast(Mapping[str, object], event)
        rows.append(_json_object(event_object, "restore_event_not_json"))
    return tuple(rows)


def _manifest_validation_errors(
    manifest_payload: Mapping[str, object],
    *,
    archive_id: str,
    expected_summary: Mapping[str, JsonValue],
) -> tuple[str, ...]:
    try:
        manifest = _json_object(
            manifest_payload,
            "manifest_not_json",
        )
    except ValueError as exc:
        return (str(exc),)

    errors: list[str] = []
    if manifest.get("schema_version") != STUDIO_AUDIT_QUARANTINE_ARCHIVE_SCHEMA_VERSION:
        errors.append("manifest_schema_unsupported")
    if manifest.get("archive_id") != archive_id:
        errors.append("manifest_archive_id_mismatch")
    if manifest.get("summary") != dict(expected_summary):
        errors.append("manifest_summary_mismatch")
    if manifest.get("artifact_count") != 1:
        errors.append("manifest_artifact_count_invalid")
    entries = manifest.get("entries")
    if not _has_archive_entry(entries):
        errors.append("manifest_archive_entry_missing")
    return tuple(errors)


def _audit_quarantine_archive_payload(
    payload: Mapping[str, object],
) -> dict[str, JsonValue]:
    result = _json_object(payload, "archive_not_json")
    if result.get("schema_version") != STUDIO_AUDIT_QUARANTINE_ARCHIVE_SCHEMA_VERSION:
        raise ValueError("archive_schema_unsupported")
    archive_id = result.get("archive_id")
    if not isinstance(archive_id, str) or not archive_id:
        raise ValueError("archive_id_invalid")
    archived_at_utc = result.get("archived_at_utc")
    if not isinstance(archived_at_utc, str) or not archived_at_utc.endswith("Z"):
        raise ValueError("archive_timestamp_invalid")
    quarantine_export = result.get("quarantine_export")
    if not isinstance(quarantine_export, Mapping):
        raise ValueError("archive_export_missing")
    _audit_quarantine_export_payload(quarantine_export)
    summary = result.get("summary")
    if not isinstance(summary, Mapping):
        raise ValueError("archive_summary_missing")
    return result


def _audit_quarantine_archive_summary(
    export_payload: Mapping[str, JsonValue],
) -> dict[str, JsonValue]:
    events = cast(list[JsonValue], export_payload["events"])
    reason_counts: dict[str, int] = {}
    for event in events:
        event_object = cast(Mapping[str, JsonValue], event)
        reason = cast(str, event_object["quarantine_reason"])
        reason_counts[reason] = reason_counts.get(reason, 0) + 1
    return {
        "archive_artifact_count": 2,
        "event_count": cast(int, export_payload["event_count"]),
        "quarantine_reason": export_payload["quarantine_reason"],
        "reason_counts": dict(sorted(reason_counts.items())),
        "retained_event_count": cast(int, export_payload["retained_event_count"]),
        "source_schema_version": cast(str, export_payload["schema_version"]),
        "truncated": cast(bool, export_payload["truncated"]),
    }


def _audit_quarantine_export_payload(
    payload: Mapping[str, object],
) -> dict[str, JsonValue]:
    result = _json_object(payload, "export_not_json")
    if result.get("schema_version") != AUDIT_QUARANTINE_EXPORT_SCHEMA_VERSION:
        raise ValueError("export_schema_unsupported")
    events = result.get("events")
    if not isinstance(events, list):
        raise ValueError("export_events_invalid")
    event_count = result.get("event_count")
    if not isinstance(event_count, int) or event_count != len(events):
        raise ValueError("export_event_count_mismatch")
    retained_event_count = result.get("retained_event_count")
    if not isinstance(retained_event_count, int) or retained_event_count < event_count:
        raise ValueError("export_retained_count_invalid")
    if not isinstance(result.get("truncated"), bool):
        raise ValueError("export_truncated_invalid")
    quarantine_reason = result.get("quarantine_reason")
    if quarantine_reason is not None and not isinstance(quarantine_reason, str):
        raise ValueError("export_quarantine_reason_invalid")
    for event in events:
        if not isinstance(event, Mapping):
            raise ValueError("export_event_invalid")
        reason = event.get("quarantine_reason")
        if not isinstance(reason, str) or not reason:
            raise ValueError("export_event_invalid")
    return result


def _has_archive_entry(entries: JsonValue | None) -> bool:
    if not isinstance(entries, list):
        return False
    for entry in entries:
        if not isinstance(entry, Mapping):
            continue
        if (
            entry.get("type") == "audit_quarantine_archive"
            and entry.get("bundle_path") == "evidence/audit-quarantine/archive.json"
        ):
            return True
    return False


def _write_json_entry(
    context: StudioJobContext,
    written_paths: list[str],
    entry_type: str,
    relative_path: str,
    payload: Mapping[str, JsonValue],
) -> dict[str, JsonValue]:
    encoded = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False)
    artifact = context.write_artifact(relative_path, f"{encoded}\n")
    written_paths.append(artifact.relative_path)
    return {
        "bundle_path": artifact.relative_path,
        "sha256": artifact.sha256,
        "size_bytes": artifact.size_bytes,
        "type": entry_type,
    }


def _write_jsonl_entry(
    context: StudioJobContext,
    written_paths: list[str],
    entry_type: str,
    relative_path: str,
    rows: Sequence[Mapping[str, JsonValue]],
) -> dict[str, JsonValue]:
    encoded_rows = (
        json.dumps(dict(row), separators=(",", ":"), sort_keys=True, allow_nan=False)
        for row in rows
    )
    payload = "\n".join(encoded_rows)
    if payload:
        payload = f"{payload}\n"
    artifact = context.write_artifact(relative_path, payload)
    written_paths.append(artifact.relative_path)
    return {
        "bundle_path": artifact.relative_path,
        "row_count": len(rows),
        "sha256": artifact.sha256,
        "size_bytes": artifact.size_bytes,
        "type": entry_type,
    }


def _json_object(payload: Mapping[str, object], error_code: str) -> dict[str, JsonValue]:
    return cast(dict[str, JsonValue], _json_value(dict(payload), error_code))


def _json_value(value: object, error_code: str) -> JsonValue:
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(error_code)
    if value is None or isinstance(value, str | int | float | bool):
        return value
    if isinstance(value, Mapping):
        result: dict[str, JsonValue] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError(error_code)
            result[key] = _json_value(item, error_code)
        return result
    if isinstance(value, Sequence) and not isinstance(value, str | bytes | bytearray):
        return [_json_value(item, error_code) for item in value]
    raise ValueError(error_code)


def _utc_now() -> datetime:
    return datetime.now(UTC)


__all__ = [
    "STUDIO_AUDIT_QUARANTINE_ARCHIVE_SCHEMA_VERSION",
    "STUDIO_AUDIT_QUARANTINE_ARCHIVE_VALIDATION_SCHEMA_VERSION",
    "STUDIO_AUDIT_QUARANTINE_ARCHIVE_RETENTION_SCHEMA_VERSION",
    "STUDIO_AUDIT_QUARANTINE_ARCHIVE_RESTORE_SCHEMA_VERSION",
    "STUDIO_AUDIT_QUARANTINE_ARCHIVE_PURGE_SCHEMA_VERSION",
    "STUDIO_AUDIT_QUARANTINE_ARCHIVE_OWNER",
    "STUDIO_AUDIT_QUARANTINE_RESTORE_OWNER",
    "STUDIO_AUDIT_QUARANTINE_ARCHIVE_KIND",
    "JsonScalar",
    "JsonValue",
    "StudioAuditQuarantineArchiveResult",
    "StudioAuditQuarantineArchiveValidation",
    "StudioAuditQuarantineArchiveRetentionEntry",
    "StudioAuditQuarantineArchiveRetentionPlan",
    "StudioAuditQuarantineArchiveRestoreResult",
    "StudioAuditQuarantineArchivePurgeResult",
    "build_studio_audit_quarantine_archive_retention_plan",
    "purge_studio_audit_quarantine_archive_prune_candidates",
    "validate_studio_audit_quarantine_archive",
    "write_studio_audit_quarantine_archive",
    "write_studio_audit_quarantine_restore",
]
