# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - Studio job task context

"""Confined artifact, seed, and control I/O for one Studio job task."""

from __future__ import annotations

import hashlib
import json
import threading
from collections.abc import Callable, Mapping
from contextlib import ExitStack
from pathlib import Path
from typing import cast

from sc_neurocore.studio.platform.jobs_models import (
    STUDIO_CONTROL_COMMAND_FILE,
    STUDIO_CONTROL_COMMAND_MAX_BYTES,
    STUDIO_CONTROL_DIR,
    STUDIO_CONTROL_SEED_DIR,
    STUDIO_SCRATCH_DIR,
    STUDIO_SEED_INPUT_DIR,
    JsonValue,
    StudioJobArtifact,
    StudioJobArtifactRefused,
    StudioJobCancelled,
    StudioJobRefused,
)
from sc_neurocore.studio.platform.jobs_paths import (
    _resolve_confined_child,
    _resolve_confined_nested_child,
)


class StudioJobContext:
    """Execution context passed to one local Studio job task.

    Parameters
    ----------
    job_id : str
        Identifier of the job.
    work_dir : Path
        Folder of the job.
    cancel_event : threading.Event
        Set when the job has to stop.
    max_artifact_bytes : int
        Largest artefact in bytes.
    """

    def __init__(
        self,
        *,
        job_id: str,
        work_dir: Path,
        cancel_event: threading.Event,
        max_artifact_bytes: int,
    ) -> None:
        self.job_id = job_id
        self._work_dir = work_dir
        self._cancel_event = cancel_event
        self._max_artifact_bytes = max_artifact_bytes
        self._artifacts: list[StudioJobArtifact] = []

    @property
    def cancelled(self) -> bool:
        """Return whether the manager requested cooperative cancellation."""
        return self._cancel_event.is_set()

    @property
    def artifacts(self) -> tuple[StudioJobArtifact, ...]:
        """Return artifacts written through this context."""
        return tuple(self._artifacts)

    def check_cancelled(self) -> None:
        """Raise when the manager requested cooperative cancellation."""
        if self.cancelled:
            raise StudioJobCancelled("Studio job was cancelled.")

    def write_artifact(self, relative_path: str, payload: bytes | str) -> StudioJobArtifact:
        """Write one size-bounded artifact below the job directory."""
        target_path = self._artifact_path(relative_path)
        data = payload.encode("utf-8") if isinstance(payload, str) else payload
        artifact = self._describe_artifact(relative_path, data)
        self._publish_artifact(target_path, data, artifact)
        return artifact

    def write_artifact_with_metadata(
        self,
        relative_path: str,
        payload: bytes,
        *,
        metadata_path: str,
        encode_metadata: Callable[[StudioJobArtifact], str],
    ) -> tuple[StudioJobArtifact, StudioJobArtifact]:
        """Check both artifact sizes before writing a payload and its metadata.

        The encoder receives the payload manifest entry. Both destinations
        must be new. Register the pair only after both files close successfully
        and remove files created by this call if either write fails.

        Parameters
        ----------
        relative_path : str
            Job-relative path of the binary payload.
        payload : bytes
            Bytes to publish without re-encoding.
        metadata_path : str
            Distinct job-relative path for the encoded metadata.
        encode_metadata : Callable[[StudioJobArtifact], str]
            Build the metadata text from the payload manifest entry.

        Returns
        -------
        tuple[StudioJobArtifact, StudioJobArtifact]
            Registered payload and metadata entries, in write order.

        Raises
        ------
        StudioJobRefused
            Both paths resolve to one file or either artifact exceeds the limit.

        Notes
        -----
        A called function raises ``OSError``: a destination exists or the filesystem cannot publish
        the pair.
        """
        target = self._artifact_path(relative_path)
        companion = self._artifact_path(metadata_path)
        if target == companion:
            raise StudioJobRefused("Studio job artifact and metadata require distinct paths.")
        artifact = self._describe_artifact(relative_path, payload)
        encoded = encode_metadata(artifact).encode("utf-8")
        metadata = self._describe_artifact(metadata_path, encoded)
        with ExitStack() as rollback:
            for path, data in ((target, payload), (companion, encoded)):
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("xb") as stream:
                    rollback.callback(path.unlink, missing_ok=True)
                    stream.write(data)
            rollback.pop_all()
        self._artifacts.extend((artifact, metadata))
        return artifact, metadata

    def _describe_artifact(self, relative_path: str, data: bytes) -> StudioJobArtifact:
        """Validate the byte ceiling and hash the payload once before publication."""
        if len(data) > self._max_artifact_bytes:
            raise StudioJobRefused("Studio job artifact exceeds configured size limit.")
        return StudioJobArtifact(
            relative_path=relative_path,
            size_bytes=len(data),
            sha256=hashlib.sha256(data).hexdigest(),
        )

    def _publish_artifact(
        self, target_path: Path, data: bytes, artifact: StudioJobArtifact
    ) -> None:
        """Register a checked artifact after its bytes have been written."""
        target_path.parent.mkdir(parents=True, exist_ok=True)
        target_path.write_bytes(data)
        self._artifacts.append(artifact)

    def append_artifact_event(
        self,
        relative_path: str,
        payload: Mapping[str, object],
    ) -> None:
        """Append one size-bounded JSON event to a confined live log."""
        target_path = self._artifact_path(relative_path)
        try:
            line = json.dumps(dict(payload), sort_keys=True, allow_nan=False) + "\n"
        except (TypeError, ValueError) as exc:
            raise StudioJobRefused("Studio job event payload must be JSON.") from exc
        data = line.encode("utf-8")
        current_size = target_path.stat().st_size if target_path.exists() else 0
        if current_size + len(data) > self._max_artifact_bytes:
            raise StudioJobRefused("Studio job event log exceeds configured size limit.")
        target_path.parent.mkdir(parents=True, exist_ok=True)
        with target_path.open("ab") as handle:
            handle.write(data)

    def publish_existing_artifact(self, relative_path: str) -> StudioJobArtifact:
        """Validate and declare an existing confined artifact in the manifest."""
        target_path = self._artifact_path(relative_path)
        if not target_path.is_file():
            raise StudioJobRefused("Studio job artifact is unavailable.")
        with target_path.open("rb") as handle:
            data = handle.read(self._max_artifact_bytes + 1)
        if len(data) > self._max_artifact_bytes:
            raise StudioJobRefused("Studio job artifact exceeds configured size limit.")
        artifact = StudioJobArtifact(
            relative_path=relative_path,
            size_bytes=len(data),
            sha256=hashlib.sha256(data).hexdigest(),
        )
        self._artifacts = [
            existing
            for existing in self._artifacts
            if existing.relative_path != artifact.relative_path
        ]
        self._artifacts.append(artifact)
        return artifact

    def scratch_directory(self) -> Path:
        """Return the private folder for files that are not finished yet.

        It shares the file system of the artefacts, so a finished file moves
        into place in one step. The supervisor removes the folder when the
        worker has stopped, however it stopped. A job that runs in a thread of
        the service has no such supervisor and removes its files itself.

        Returns
        -------
        Path
            Existing folder below the job directory.
        """
        folder = self._work_dir / STUDIO_SCRATCH_DIR
        folder.mkdir(mode=0o700, exist_ok=True)
        return folder

    def recording_output_path(self, relative_path: str) -> Path:
        """Return a confined output path for an authority-selected recording name."""
        return self._artifact_path(relative_path)

    def publish_recording_output(self, relative_path: str, *, max_bytes: int) -> StudioJobArtifact:
        """Register a bounded file without loading a recording into memory."""
        target = self.recording_output_path(relative_path)
        with target.open("rb") as handle:
            size = target.stat().st_size
            if size <= 0 or size > max_bytes:
                raise StudioJobRefused("Recording result exceeds its configured size limit.")
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        artifact = StudioJobArtifact(relative_path=relative_path, size_bytes=size, sha256=digest)
        self._artifacts.append(artifact)
        return artifact

    def recording_seed_path(self, relative_path: str, *, max_bytes: int) -> Path:
        """Find an authority-staged file in the worker's private input directory."""
        target = _resolve_confined_nested_child(
            root=self._work_dir,
            subdirectory=STUDIO_SEED_INPUT_DIR,
            relative_path=relative_path,
            error_message="Studio recording input escapes its seed directory.",
        )
        if not target.is_file() or not 0 < target.stat().st_size <= max_bytes:
            raise StudioJobRefused("Recording source is unavailable or exceeds its limit.")
        return target

    def read_seed_input(self, relative_path: str) -> bytes:
        """Read one confined, size-bounded submission seed payload."""
        target_path = _resolve_confined_nested_child(
            root=self._work_dir,
            subdirectory=STUDIO_SEED_INPUT_DIR,
            relative_path=relative_path,
            error_message="Studio job seed-input path escapes the seed directory.",
        )
        if not target_path.is_file():
            raise StudioJobArtifactRefused("Studio job seed input is unavailable.")
        with target_path.open("rb") as handle:
            data = handle.read(self._max_artifact_bytes + 1)
        if len(data) > self._max_artifact_bytes:
            raise StudioJobRefused("Studio job seed input exceeds configured size limit.")
        return data

    def poll_control_command(self) -> dict[str, JsonValue] | None:
        """Consume one pending JSON control command exactly once."""
        command_path = self._work_dir / STUDIO_CONTROL_DIR / STUDIO_CONTROL_COMMAND_FILE
        try:
            with command_path.open("rb") as handle:
                raw = handle.read(STUDIO_CONTROL_COMMAND_MAX_BYTES + 1)
        except FileNotFoundError:
            return None
        command_path.unlink(missing_ok=True)
        if len(raw) > STUDIO_CONTROL_COMMAND_MAX_BYTES:
            raise StudioJobRefused("Studio job control command exceeds configured size limit.")
        try:
            decoded = json.loads(raw.decode("utf-8"))
            json.dumps(decoded, allow_nan=False)
        except ValueError as exc:
            raise StudioJobRefused("Studio job control command is not valid JSON.") from exc
        if not isinstance(decoded, dict):
            raise StudioJobRefused("Studio job control command must be a JSON object.")
        return cast(dict[str, JsonValue], decoded)

    def read_control_seed(self, relative_path: str) -> bytes:
        """Read one confined, size-bounded control seed payload."""
        target_path = _resolve_confined_nested_child(
            root=self._work_dir,
            subdirectory=STUDIO_CONTROL_SEED_DIR,
            relative_path=relative_path,
            error_message="Studio job control-seed path escapes the control-seed directory.",
        )
        if not target_path.is_file():
            raise StudioJobArtifactRefused("Studio job control seed is unavailable.")
        with target_path.open("rb") as handle:
            data = handle.read(self._max_artifact_bytes + 1)
        if len(data) > self._max_artifact_bytes:
            raise StudioJobRefused("Studio job control seed exceeds configured size limit.")
        return data

    def _artifact_path(self, relative_path: str) -> Path:
        """Resolve one artifact path below the job directory."""
        return _resolve_confined_child(
            root=self._work_dir,
            relative_path=relative_path,
            error_message="Studio job artifact path escapes the job directory.",
        )
