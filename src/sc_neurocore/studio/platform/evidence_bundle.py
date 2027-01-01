# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - Studio evidence bundle export

"""Evidence bundle export contracts for SC-NeuroCore Studio.

On-disk bundle assembly lives here. Payload normalisation for each evidence
kind lives in ``evidence_bundle_payloads``; the receipt each subject carries and
the verification of the whole pack live in ``evidence_receipt`` and
``evidence_chain``.

A bundle is verified before it is written. A payload that arrives already
carrying a produced receipt keeps it, so the pack records what actually ran;
one that does not is sealed here and marked ``exported``, which attests only
what the exporter received. If the pack contradicts itself — a payload that no
longer matches its seal, an input that is absent, two subjects that disagree
about the model — the export fails instead of producing an artefact that looks
sealed.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import TypeAlias, cast

from sc_neurocore.studio.evidence_chain import (
    EVIDENCE_VERIFIER_VERSION,
    EvidenceChainReport,
    verify_evidence_chain,
)
from sc_neurocore.studio.evidence_classification import (
    STUDIO_EVIDENCE_CLASSIFICATIONS,
    STUDIO_EVIDENCE_TERMINAL_STATUSES,
)
from sc_neurocore.studio.evidence_receipt import read_evidence_receipt
from sc_neurocore.studio.platform.jobs import (
    StudioJobArtifactPayload,
    StudioJobContext,
    StudioJobRecord,
)
from sc_neurocore.studio.platform.evidence_bundle_payloads import (
    JsonScalar,
    JsonValue,
    _action_evidence_payload,
    _is_action_evidence_artifact,
    _json_object,
    _producing_job_id,
    _safe_bundle_artifact_path,
)
from sc_neurocore.studio.platform.evidence_bundle_records import (
    bundle_json_object,
    refuse_contradictions,
    seal_evidence_records,
)

STUDIO_EVIDENCE_BUNDLE_SCHEMA_VERSION = "studio.evidence-bundle.v1"
UTC = timezone.utc
StudioArtifactReader: TypeAlias = Callable[[str, str], StudioJobArtifactPayload]


@dataclass(frozen=True, slots=True)
class StudioEvidenceBundleResult:
    """Path-free result returned after writing a Studio evidence bundle.

    Attributes
    ----------
    bundle_id : str
        Stable bundle identifier derived from the evidence job ID.
    manifest : dict[str, JsonValue]
        JSON manifest describing every file written into the bundle.
    summary : dict[str, JsonValue]
        Path-free aggregate counts for operator review and UI rendering.
    artifact_paths : tuple[str, ...]
        Bundle-relative artifact paths written through the Studio job context.
    """

    bundle_id: str
    manifest: dict[str, JsonValue]
    summary: dict[str, JsonValue]
    artifact_paths: tuple[str, ...]

    def to_public_dict(self) -> dict[str, JsonValue]:
        """Return the path-free evidence bundle result."""
        return {
            "artifact_paths": list(self.artifact_paths),
            "bundle_id": self.bundle_id,
            "manifest": self.manifest,
            "schema_version": STUDIO_EVIDENCE_BUNDLE_SCHEMA_VERSION,
            "summary": self.summary,
        }


def write_studio_evidence_bundle(
    context: StudioJobContext,
    *,
    project_payload: Mapping[str, object] | None = None,
    simulation_payloads: Sequence[Mapping[str, object]] = (),
    analysis_payloads: Sequence[Mapping[str, object]] = (),
    model_scan_payloads: Sequence[Mapping[str, object]] = (),
    weight_restore_payloads: Sequence[Mapping[str, object]] = (),
    weight_restore_attach_payloads: Sequence[Mapping[str, object]] = (),
    default_flow_runs: Sequence[Mapping[str, object]] = (),
    default_flow_attestations: Sequence[Mapping[str, object]] = (),
    job_records: Sequence[StudioJobRecord] = (),
    artifact_reader: StudioArtifactReader | None = None,
    audit_export: Mapping[str, object] | None = None,
    command_replay: Mapping[str, object] | None = None,
    clock: Callable[[], datetime] | None = None,
) -> StudioEvidenceBundleResult:
    """Write a path-confined Studio evidence bundle into a job context.

    Parameters
    ----------
    context : StudioJobContext
        Studio job context that owns the bundle files and enforces artifact
        path confinement, byte ceilings, and SHA-256 manifests.
    project_payload : Mapping[str, object] | None, default=None
        Optional saved Studio project payload from ``load_project``.
    simulation_payloads : Sequence[Mapping[str, object]], default=()
        Optional Studio simulation responses carrying run metadata. Both
        ``studio.simulation-run.v2``, which the Studio emits, and
        ``studio.simulation-run.v1``, which older exports carry, are accepted:
        a bundle assembled from a saved workspace must not refuse the responses
        that workspace was recorded with. v2 adds the custody fields —
        ``raw_sha256`` over the full-resolution block and
        ``state_custody_complete`` — so a v1 payload in a bundle records a run
        whose custody was never established, and says so by their absence.
    analysis_payloads : Sequence[Mapping[str, object]], default=()
        Optional Studio analysis responses carrying ``studio.analysis-result.v1``
        analysis metadata.
    model_scan_payloads : Sequence[Mapping[str, object]], default=()
        Optional Studio model-scan responses carrying ``studio.model-scan.v1``
        scan metadata classified as analysis evidence.
    weight_restore_payloads : Sequence[Mapping[str, object]], default=()
        Optional Studio training weight-restore responses carrying
        ``studio.training.weight-restore.v1`` materialization evidence classified
        as training evidence.
    weight_restore_attach_payloads : Sequence[Mapping[str, object]], default=()
        Optional Studio training weight-restore attach responses carrying
        ``studio.training.weight-restore-attach.v1`` evidence classified as
        training evidence.
    default_flow_runs : Sequence[Mapping[str, object]], default=()
        Optional guided default-flow run responses carrying reproducibility
        fingerprints.
    default_flow_attestations : Sequence[Mapping[str, object]], default=()
        Optional guided default-flow attestations for the supplied run
        responses.
    job_records : Sequence[StudioJobRecord], default=()
        Completed or failed Studio job records to preserve with their declared
        artifacts. Artifacts ending in ``evidence.json`` must carry the
        ``studio.action-evidence.v1`` contract and are classified as
        first-class action evidence in the bundle manifest.
    artifact_reader : StudioArtifactReader | None, default=None
        Reader used to fetch verified job artifact bytes. Required when
        ``job_records`` contains artifacts. Returned metadata and bytes are
        checked against the captured source record before copying; a newer
        or substituted declaration cannot silently change that snapshot.
    audit_export : Mapping[str, object] | None, default=None
        Optional path-free audit export payload.
    command_replay : Mapping[str, object] | None, default=None
        Optional JSON replay metadata, such as API method, route, request
        digest, and operator note.
    clock : Callable[[], datetime] | None, default=None
        Optional UTC clock for deterministic tests.

    Returns
    -------
    StudioEvidenceBundleResult
        Path-free manifest and artifact list for the generated bundle.

    Raises
    ------
    ValueError
        If job artifacts are supplied without an artifact reader or do not match
        their record.

    Notes
    -----
    A called function raises ``EvidenceRecordRefused`` if a supplied record or the replay metadata
    cannot go into a bundle, or if records contradict each other. Nothing is written for a record
    that is refused.
    """
    now = (clock or _utc_now)().astimezone(UTC).replace(microsecond=0)
    bundle_id = f"seb_{context.job_id}"
    written_paths: list[str] = []
    entries: list[dict[str, JsonValue]] = []
    subjects: dict[str, Mapping[str, JsonValue]] = {}

    for sealed in seal_evidence_records(
        project_payload=project_payload,
        simulation_payloads=simulation_payloads,
        analysis_payloads=analysis_payloads,
        model_scan_payloads=model_scan_payloads,
        weight_restore_payloads=weight_restore_payloads,
        weight_restore_attach_payloads=weight_restore_attach_payloads,
        default_flow_runs=default_flow_runs,
        default_flow_attestations=default_flow_attestations,
    ):
        entry = _write_json_entry(
            context, written_paths, sealed.entry_type, sealed.path, sealed.payload
        )
        entry["evidence_classification"] = sealed.classification
        entry["receipt_id"] = _receipt_id_of(sealed.payload)
        subjects[str(entry["bundle_path"])] = sealed.payload
        entries.append(entry)

    for entry_type, path, unclassified in (
        ("audit_export", "evidence/audit-export.json", audit_export),
        ("command_replay", "evidence/command-replay.json", command_replay),
    ):
        if unclassified is not None:
            payload = bundle_json_object(unclassified, entry_type)
            entries.append(_write_json_entry(context, written_paths, entry_type, path, payload))

    if any(record.artifacts for record in job_records) and artifact_reader is None:
        raise ValueError("Studio evidence bundle requires an artifact reader for jobs.")
    reader = cast(StudioArtifactReader, artifact_reader)
    for record in job_records:
        record_path = f"evidence/jobs/{record.job_id}/record.json"
        entries.append(
            _write_json_entry(
                context,
                written_paths,
                "job_record",
                record_path,
                _json_object(
                    record.to_public_dict(),
                    "Studio job record must be JSON.",
                ),
            )
        )
        for artifact in record.artifacts:
            safe_relative_path = _safe_bundle_artifact_path(artifact.relative_path)
            bundle_path = f"evidence/jobs/{record.job_id}/artifacts/{safe_relative_path}"
            artifact_payload = reader(record.job_id, artifact.relative_path)
            if (
                artifact_payload.artifact != artifact
                or len(artifact_payload.payload) != artifact.size_bytes
                or hashlib.sha256(artifact_payload.payload).hexdigest() != artifact.sha256
            ):
                raise ValueError("Studio evidence artifact does not match its source record.")
            written = context.write_artifact(bundle_path, artifact_payload.payload)
            written_paths.append(written.relative_path)
            entry = _job_artifact_entry(
                record=record,
                source_path=artifact.relative_path,
                bundle_path=written.relative_path,
                sha256=written.sha256,
                size_bytes=written.size_bytes,
                payload=artifact_payload.payload,
            )
            if entry["type"] == "action_evidence":
                action_payload = _action_evidence_payload(
                    artifact_payload.payload,
                    source_job_id=_producing_job_id(record.job_id, artifact.relative_path),
                )
                subjects[written.relative_path] = action_payload
                entry["receipt_id"] = _receipt_id_of(action_payload)
            entries.append(entry)

    chain = verify_evidence_chain(subjects, now=now)
    refuse_contradictions(chain)
    chain_entry = _write_json_entry(
        context,
        written_paths,
        "evidence_chain",
        "evidence/chain.json",
        cast(dict[str, JsonValue], chain.to_public_dict()),
    )
    entries.append(chain_entry)

    summary = _bundle_summary(
        entries,
        artifact_path_count=len(written_paths) + 1,
        job_records=job_records,
        chain=chain,
    )
    manifest: dict[str, JsonValue] = {
        "artifact_count": len(entries),
        "bundle_id": bundle_id,
        "created_at_utc": now.isoformat().replace("+00:00", "Z"),
        "entries": cast(list[JsonValue], entries),
        "job_ids": [record.job_id for record in job_records],
        "schema_version": STUDIO_EVIDENCE_BUNDLE_SCHEMA_VERSION,
        "summary": summary,
    }
    manifest_entry = _write_json_entry(
        context,
        written_paths,
        "manifest",
        "evidence/manifest.json",
        manifest,
    )
    manifest["manifest_artifact"] = manifest_entry
    return StudioEvidenceBundleResult(
        bundle_id=bundle_id,
        manifest=manifest,
        summary=summary,
        artifact_paths=tuple(written_paths),
    )


def _bundle_summary(
    entries: Sequence[Mapping[str, JsonValue]],
    *,
    artifact_path_count: int,
    job_records: Sequence[StudioJobRecord],
    chain: EvidenceChainReport,
) -> dict[str, JsonValue]:
    entry_type_counts: dict[str, int] = {}
    evidence_classification_counts: dict[str, int] = {}
    source_job_kind_counts: dict[str, int] = {}
    source_job_owner_counts: dict[str, int] = {}

    for entry in entries:
        entry_type = entry.get("type")
        # Named invariant (owner ruling 2026-12-18): every entry is built in this module
        # with a literal text type, so the false branch is never taken.
        if isinstance(entry_type, str):  # pragma: no branch - named invariant
            entry_type_counts[entry_type] = entry_type_counts.get(entry_type, 0) + 1
        classification = entry.get("evidence_classification")
        if isinstance(classification, str):
            evidence_classification_counts[classification] = (
                evidence_classification_counts.get(classification, 0) + 1
            )

    for record in job_records:
        source_job_kind_counts[record.kind] = source_job_kind_counts.get(record.kind, 0) + 1
        source_job_owner_counts[record.owner] = source_job_owner_counts.get(record.owner, 0) + 1

    return {
        "artifact_path_count": artifact_path_count,
        "chain_complete": chain.complete,
        "chain_verdict_counts": cast(dict[str, JsonValue], dict(chain.verdict_counts())),
        "chain_verified": chain.verified,
        "chain_verifier_version": EVIDENCE_VERIFIER_VERSION,
        "entry_count": len(entries),
        "entry_type_counts": dict(sorted(entry_type_counts.items())),
        "evidence_classification_counts": dict(sorted(evidence_classification_counts.items())),
        "known_evidence_classifications": cast(
            list[JsonValue],
            sorted(STUDIO_EVIDENCE_CLASSIFICATIONS),
        ),
        "known_terminal_statuses": cast(
            list[JsonValue],
            sorted(STUDIO_EVIDENCE_TERMINAL_STATUSES),
        ),
        "source_job_count": len(job_records),
        "source_job_kind_counts": dict(sorted(source_job_kind_counts.items())),
        "source_job_owner_counts": dict(sorted(source_job_owner_counts.items())),
    }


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


def _receipt_id_of(payload: Mapping[str, JsonValue]) -> str:
    """Return the receipt identifier a sealed payload carries."""
    receipt = read_evidence_receipt(payload)
    return receipt.receipt_id if receipt is not None else ""


def _job_artifact_entry(
    *,
    record: StudioJobRecord,
    source_path: str,
    bundle_path: str,
    sha256: str,
    size_bytes: int,
    payload: bytes,
) -> dict[str, JsonValue]:
    entry: dict[str, JsonValue] = {
        "bundle_path": bundle_path,
        "sha256": sha256,
        "size_bytes": size_bytes,
        "source_job_artifact_path": source_path,
        "source_job_id": record.job_id,
        "type": "job_artifact",
    }
    if _is_action_evidence_artifact(source_path):
        action_evidence = _action_evidence_payload(
            payload, source_job_id=_producing_job_id(record.job_id, source_path)
        )
        entry.update(
            {
                "action_kind": action_evidence["action_kind"],
                "action_status": action_evidence["status"],
                "evidence_classification": action_evidence["evidence_classification"],
                "payload_sha256": action_evidence["payload_sha256"],
                "type": "action_evidence",
            }
        )
    return entry


def _utc_now() -> datetime:
    return datetime.now(UTC)


__all__ = [
    "STUDIO_EVIDENCE_BUNDLE_SCHEMA_VERSION",
    "JsonScalar",
    "JsonValue",
    "StudioArtifactReader",
    "StudioEvidenceBundleResult",
    "write_studio_evidence_bundle",
]
