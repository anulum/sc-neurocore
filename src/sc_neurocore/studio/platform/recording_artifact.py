# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Verified Studio recording downloads

"""Check recording receipts and spool verified chunks under their own byte ceiling."""

from __future__ import annotations

import hashlib
from collections.abc import Iterator
from contextlib import ExitStack
from dataclasses import dataclass
from tempfile import TemporaryFile
from typing import BinaryIO

from sc_neurocore.studio.platform.jobs_models import (
    StudioJobArtifact,
    StudioJobArtifactRefused,
    StudioJobRecord,
)
from sc_neurocore.studio.platform.recording_limits import MAX_RECORDING_BYTES, RECORDING_CHUNK_BYTES
from sc_neurocore.studio.project_dataset_export_request import (
    DATASET_EXPORT_ACTION,
    DATASET_EXPORT_ARTIFACT,
)
from sc_neurocore.studio.recording_request import (
    RECORDING_CODEC_ARTIFACT,
    RECORDING_EXPORT_ARTIFACT,
    RECORDING_IMPORT_ARTIFACTS,
    is_event_recording_kind,
)

_OUTPUT_BY_ACTION = {
    "encode": RECORDING_CODEC_ARTIFACT,
    "export": RECORDING_EXPORT_ARTIFACT,
    DATASET_EXPORT_ACTION: DATASET_EXPORT_ARTIFACT,
}


def recording_job_limit(record: StudioJobRecord) -> int | None:
    """Resolve the independently admitted recording ceiling for a real recording job."""
    action = record.admission.get("recording_action")
    bound = record.admission.get("recording_max_bytes")
    if (
        record.kind != "analysis"
        or action not in ("inspect", "encode", "verify", "export", "import", DATASET_EXPORT_ACTION)
        or type(bound) is not int
        or not 0 < bound <= MAX_RECORDING_BYTES
    ):
        return None
    return bound


def recording_artifact_for(record: StudioJobRecord, actor: str) -> StudioJobArtifact:
    """Bind an actor-owned completed job to a declared, reviewed recording output."""
    limit = recording_job_limit(record)
    if record.owner != actor or limit is None:
        raise KeyError(record.job_id)
    action = record.admission.get("recording_action")
    name = _OUTPUT_BY_ACTION.get(action) if isinstance(action, str) else None
    receipt = record.result
    if action == "import" and isinstance(receipt, dict):
        kind = receipt.get("source_kind")
        if is_event_recording_kind(kind):
            name = RECORDING_IMPORT_ARTIFACTS[kind]
    if (
        action == DATASET_EXPORT_ACTION
        and isinstance(receipt, dict)
        and receipt.get("format", "npz") != record.admission.get("recording_export_format", "npz")
    ):
        raise StudioJobArtifactRefused("The export format does not match its verified receipt.")
    if record.status != "completed" or name is None:
        raise StudioJobArtifactRefused("This recording job has no completed download.")
    for artifact in record.artifacts:
        if (
            artifact.relative_path == name
            and 0 < artifact.size_bytes <= limit
            and isinstance(receipt, dict)
            and receipt.get("schema_version") == "studio.recording.result.v1"
            and receipt.get("action") == action
            and receipt.get("verified") is True
            and receipt.get("artifact_sha256") == artifact.sha256
            and receipt.get("artifact_bytes") == artifact.size_bytes
        ):
            return artifact
    raise StudioJobArtifactRefused("The recording output does not match its verified receipt.")


@dataclass(frozen=True, slots=True)
class RecordingArtifact:
    """An unlinked, immutable snapshot of one verified download."""

    artifact: StudioJobArtifact
    stream: BinaryIO

    def chunks(self, chunk_bytes: int = RECORDING_CHUNK_BYTES) -> Iterator[bytes]:
        """Stream bounded chunks and release the snapshot on completion."""
        with self.stream:
            while chunk := self.stream.read(chunk_bytes):
                yield chunk


def spool_verified_recording(
    artifact: StudioJobArtifact,
    chunks: Iterator[bytes],
    *,
    max_bytes: int,
) -> RecordingArtifact:
    """Verify complete size and SHA-256 before returning any downloadable bytes."""
    if not 0 < artifact.size_bytes <= max_bytes:
        raise StudioJobArtifactRefused("Recording download exceeds its byte limit.")
    digest = hashlib.sha256()
    size = 0
    with ExitStack() as pending:
        stream = pending.enter_context(TemporaryFile("w+b"))
        for chunk in chunks:
            size += len(chunk)
            if size > artifact.size_bytes:
                raise StudioJobArtifactRefused("Recording download exceeds its declared size.")
            stream.write(chunk)
            digest.update(chunk)
        if size != artifact.size_bytes or digest.hexdigest() != artifact.sha256:
            raise StudioJobArtifactRefused("Recording download failed integrity verification.")
        stream.seek(0)
        download = RecordingArtifact(artifact, stream)
        pending.pop_all()
        return download
