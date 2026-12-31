# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — project dataset custody

"""Persist signed dataset bundles beside the project's immutable revisions."""

import os
import stat
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from re import fullmatch
from tempfile import TemporaryDirectory

from sc_neurocore.studio.platform.jobs_models import StudioJobArtifact
from sc_neurocore.studio.platform.recording_artifact import (
    RecordingArtifact,
    spool_verified_recording,
)
from sc_neurocore.studio.project import _safe_name, _store
from sc_neurocore.studio.project_dataset_record import DatasetApproval, ProjectDataset
from sc_neurocore.studio.recording_request import EventRecordingKind
from sc_neurocore.studio.workspace_lock import entry_path
from sc_neurocore.studio.workspace_schema import dump_canonical, write_atomic
from sc_neurocore.studio.workspace_store import WorkspaceConflict, WorkspaceStore

_RECORD_BYTES = 16 << 10


class DatasetStorageConflict(ValueError):
    """The persisted record conflicts with the independently selected attachment."""


class DatasetExportLimitExceeded(ValueError):
    """The selected stored recording exceeds the operator's export limit."""


def _directory(path: Path, *, create: bool = False) -> Path:
    """Require a directory inside its selected ordinary parent."""
    if create:
        path.mkdir(mode=0o700, exist_ok=True)
    if not stat.S_ISDIR(path.lstat().st_mode) or path.resolve(strict=True) != path:
        raise OSError("Project dataset storage is unavailable.")
    return path


def _flush_directory(path: Path) -> None:
    """Make the dataset directory publication durable."""
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _project(
    store: WorkspaceStore,
    name: str,
    *,
    actor: str,
    is_admin: bool,
    expected: int | None = None,
    project_id: str | None = None,
) -> Path:
    """Check workspace access, project and revision while the workspace is locked."""
    workspace = store.workspace_dir(name)
    if workspace.is_symlink() or not store.owner_allowed(name, actor=actor, is_admin=is_admin):
        raise KeyError(name)
    current = store.head_revision(name)
    if current is None:
        raise KeyError(name)
    store.require_project(name, project_id)
    if expected is not None and expected != current:
        raise WorkspaceConflict(expected=expected, actual=current)
    return _directory(workspace)


def _read_record(path: Path) -> ProjectDataset:
    """Read a finite server-owned receipt and match its physical directory identity."""
    record = path / "record.json"
    _directory(path / "bundle")
    if not stat.S_ISREG(record.lstat().st_mode):
        raise OSError("Project dataset record is unavailable.")
    with record.open("rb") as stream:
        raw = stream.read(_RECORD_BYTES + 1)
    if len(raw) > _RECORD_BYTES:
        raise OSError("Project dataset record exceeds its byte limit.")
    result = ProjectDataset.model_validate_json(raw)
    if result.dataset_id != path.name:
        raise OSError("Project dataset record differs from its directory identity.")
    return result


@dataclass(frozen=True, slots=True)
class DatasetStage:
    """Private storage and the exact project identity observed before verification."""

    directory: Path
    workspace_device: int
    workspace_inode: int
    revision_digest: str


def _revision_digest(store: WorkspaceStore, name: str, revision: int) -> str:
    """Bind the complete immutable revision, including its identity and saved state."""
    document = store.load(name, revision=revision)
    return "sha256:" + sha256(dump_canonical(document).encode("utf-8")).hexdigest()


@contextmanager
def project_dataset_stage(
    project: str, revision: int, *, actor: str, is_admin: bool, project_id: str | None = None
) -> Iterator[DatasetStage]:
    """Check the selected revision and allocate an isolated same-volume staging directory.

    Parameters
    ----------
    project : str
        Workspace name.
    revision : int
        Revision that must be the current one.
    actor : str
        Authenticated principal checked against the workspace.
    is_admin : bool
        Whether the caller holds administrative privilege.
    project_id : str | None, default=None
        The project that the caller opened; None takes whatever has the name now.

    Yields
    ------
    DatasetStage
        The private directory with the identity of the project that was selected.

    Raises
    ------
    KeyError
        The workspace does not exist or is not accessible to ``actor``.
    WorkspaceReplaced
        The name does not hold the project ``project_id`` any more.
    WorkspaceConflict
        ``revision`` is not the current one.
    """
    name = _safe_name(project)
    store = _store()
    with store.lock(name):
        workspace = _project(
            store, name, actor=actor, is_admin=is_admin, expected=revision, project_id=project_id
        ).stat()
        digest = _revision_digest(store, name, revision)
    intake = _directory(store.root / ".dataset-intake", create=True)
    with TemporaryDirectory(prefix="approved-", dir=intake) as directory:
        yield DatasetStage(Path(directory), workspace.st_dev, workspace.st_ino, digest)


def publish_project_dataset(
    project: str,
    revision: int,
    *,
    actor: str,
    is_admin: bool,
    job_id: str,
    source_kind: EventRecordingKind,
    approval: DatasetApproval,
    stage: DatasetStage,
) -> ProjectDataset:
    """Publish the staged bundle only if the authorized revision is still current.

    Identical conversions on the same revision share a stable actor-owned
    record. The existing project lock serializes publication, saves and deletion.
    """
    name = _safe_name(project)
    store = _store()
    actor_key = sha256(actor.encode()).hexdigest()
    identity = sha256(f"{revision}:{approval.conversion.digest}".encode("ascii")).hexdigest()
    result = ProjectDataset(
        dataset_id=identity,
        project=name,
        revision=revision,
        revision_digest=stage.revision_digest,
        job_id=job_id,
        source_kind=source_kind,
        artifact=approval,
    )
    _directory(stage.directory / "bundle")
    write_atomic(stage.directory / "record.json", result.model_dump_json() + "\n")
    with store.lock(name):
        workspace = _project(store, name, actor=actor, is_admin=is_admin, expected=revision)
        current = workspace.stat()
        if (current.st_dev, current.st_ino) != (
            stage.workspace_device,
            stage.workspace_inode,
        ) or _revision_digest(store, name, revision) != stage.revision_digest:
            raise DatasetStorageConflict(
                "The selected project changed while verifying the dataset."
            )
        datasets = _directory(workspace / "datasets", create=True)
        _flush_directory(workspace)
        actor_root = _directory(datasets / actor_key, create=True)
        _flush_directory(datasets)
        target = entry_path(actor_root, identity)
        if target.exists() or target.is_symlink():
            existing = _read_record(_directory(target))
            if (
                existing.project != name
                or existing.revision != revision
                or existing.revision_digest != stage.revision_digest
                or existing.source_kind != source_kind
                or existing.artifact != approval
            ):
                raise DatasetStorageConflict("The dataset already has a different approved record.")
            return existing
        stage.directory.rename(target)
        _flush_directory(actor_root)
    return result


def list_project_datasets(
    project: str, actor: str, *, is_admin: bool, project_id: str | None = None
) -> tuple[ProjectDataset, ...]:
    """Read the actor's server-owned associations even after saving another revision.

    Parameters
    ----------
    project : str
        Workspace name.
    actor : str
        Authenticated principal whose datasets are listed.
    is_admin : bool
        Whether the caller holds administrative privilege.
    project_id : str | None, default=None
        The project that the caller opened; None takes whatever has the name now.

    Returns
    -------
    tuple[ProjectDataset, ...]
        The records in the order of their identities. They do not state the project.

    Raises
    ------
    KeyError
        The workspace does not exist or is not accessible to ``actor``.
    WorkspaceReplaced
        The name does not hold the project ``project_id`` any more.
    """
    name = _safe_name(project)
    store = _store()
    with store.lock(name):
        workspace = _project(store, name, actor=actor, is_admin=is_admin, project_id=project_id)
        actor_root = workspace / "datasets" / sha256(actor.encode()).hexdigest()
        try:
            _directory(workspace / "datasets")
            ordinary = _directory(actor_root)
        except FileNotFoundError:
            return ()
        return tuple(
            _read_record(_directory(child))
            for child in sorted(ordinary.iterdir())
            if fullmatch(r"[0-9a-f]{64}", child.name)
        )


@contextmanager
def _recording_source(path: Path) -> Iterator[int]:
    """Keep the ordinary source file open under the project lock during spooling."""
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise OSError("The saved recording is not an ordinary file.")
        yield fd
    finally:
        os.close(fd)


@contextmanager
def _selected_dataset(
    project: str, actor: str, dataset_id: str, *, is_admin: bool
) -> Iterator[tuple[WorkspaceStore, str, Path]]:
    """Lock the actor-owned dataset while consuming its exact stored selection."""
    if not fullmatch(r"[0-9a-f]{64}", dataset_id):
        raise KeyError(dataset_id)
    name = _safe_name(project)
    store = _store()
    with store.lock(name):
        workspace = _project(store, name, actor=actor, is_admin=is_admin)
        try:
            base = _directory(workspace / "datasets")
            actor_root = _directory(base / sha256(actor.encode()).hexdigest())
            path = _directory(entry_path(actor_root, dataset_id))
        except FileNotFoundError:
            raise KeyError(dataset_id) from None
        yield store, name, path


def select_project_dataset_export(
    project: str, actor: str, dataset_id: str, revision: int, max_bytes: int, *, is_admin: bool
) -> ProjectDataset:
    """Verify the actor's exact saved revision and stored recording before admission."""
    with _selected_dataset(project, actor, dataset_id, is_admin=is_admin) as (store, name, path):
        record = _read_record(path)
        if (
            record.project != name
            or record.revision != revision
            or _revision_digest(store, name, revision) != record.revision_digest
        ):
            raise DatasetStorageConflict("The selected dataset revision no longer matches.")
        if record.source_kind != "nwb":
            artifact, source = _dataset_recording(record.artifact, path)
            if artifact.size_bytes > max_bytes:
                raise DatasetExportLimitExceeded(
                    "The selected recording exceeds the export byte allowance."
                )
            with _recording_source(source) as fd:
                _verify_dataset_recording(fd, artifact)
        return record


def download_project_dataset(
    project: str, actor: str, dataset_id: str, max_bytes: int, *, is_admin: bool
) -> RecordingArtifact:
    """Verify and spool one owned dataset target before returning any bytes."""
    with _selected_dataset(project, actor, dataset_id, is_admin=is_admin) as (_, _, path):
        artifact, source = _dataset_recording(_read_record(path).artifact, path)
        with _recording_source(source) as fd:
            chunks = iter(lambda: os.read(fd, 128 << 10), b"")
            return spool_verified_recording(artifact, chunks, max_bytes=max_bytes)


def _dataset_recording(approval: DatasetApproval, path: Path) -> tuple[StudioJobArtifact, Path]:
    """Locate the digest-addressed recording in the selected ordinary directory."""
    target = approval.target
    if target.digest_basis != "raw_bytes":
        raise OSError("The saved target lacks its raw recording identity.")
    objects = _directory(path / "bundle" / "objects")
    digest = target.digest[7:]
    artifact = StudioJobArtifact(
        relative_path="recording.slog", size_bytes=int(target.byte_length), sha256=digest
    )
    return artifact, objects / digest


def _verify_dataset_recording(fd: int, artifact: StudioJobArtifact) -> None:
    """Hash the approved byte count from its open descriptor without making a copy."""
    remaining = artifact.size_bytes
    if os.fstat(fd).st_size != remaining:
        raise DatasetStorageConflict("The saved recording length differs from its signed approval.")
    digest = sha256()
    while remaining:
        block = os.read(fd, min(remaining, 128 << 10))
        if not block:
            raise DatasetStorageConflict("The saved recording ended before its approved length.")
        digest.update(block)
        remaining -= len(block)
    if os.read(fd, 1) or digest.hexdigest() != artifact.sha256:
        raise DatasetStorageConflict("The saved recording differs from its signed approval.")
