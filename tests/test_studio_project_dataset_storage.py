# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — signed project dataset storage and approval

"""Attach, list, select and download signed datasets in a real project store.

The Bridge catalogue that stages a signed conversion is optional, so it is
installed as a small module at its import name. The project store, the dataset
records, the byte verification and the spooled download are the real code.
"""

from __future__ import annotations

import dataclasses
import json
import os
import sys
from collections.abc import Iterator
from hashlib import sha256
from pathlib import Path
from types import ModuleType

import pytest

from sc_neurocore.studio.platform.jobs_models import (
    StudioJobArtifact,
    StudioJobArtifactRefused,
    StudioJobRecord,
)
from sc_neurocore.studio.platform.recording_artifact import (
    recording_artifact_for,
    spool_verified_recording,
)
from sc_neurocore.studio.platform.storage_dataset_approval_configuration import (
    DIGEST_ENV,
    ROOT_ENV,
)
from sc_neurocore.studio.project import save_project
from sc_neurocore.studio.project_dataset_approval import (
    DatasetApprovalUnavailable,
    approved_datasets_available,
    attach_recording_dataset,
)
from sc_neurocore.studio.project_dataset_record import DatasetApproval, ProjectDataset
from sc_neurocore.studio.recording_request import EventRecordingKind
from sc_neurocore.studio.workspace_datasets import (
    DatasetExportLimitExceeded,
    DatasetStorageConflict,
    download_project_dataset,
    list_project_datasets,
    project_dataset_stage,
    publish_project_dataset,
    select_project_dataset_export,
)
from sc_neurocore.studio.workspace_store import WorkspaceConflict
from tests.traced_interpreter import NO_TRACER, TRACER, run_with_a_pause

_PROJECT = "Owned session"
_ACTOR = "alice"
_SOURCE = b"original camera recording"
_TARGET = b"approved spike log recording"
_CONVERSION = b"conversion receipt"
_JOB = "sj_0123456789abcdef"
_CATALOGUE = "sha256:" + "c" * 64


def _ref(data: bytes, basis: str = "raw_bytes") -> dict[str, str]:
    """Describe exact bytes as a Bridge content reference.

    Parameters
    ----------
    data : bytes
        Referenced content.
    basis : str, default="raw_bytes"
        Digest basis named by the reference.

    Returns
    -------
    dict[str, str]
        Content reference fields.
    """
    return {
        "digest": "sha256:" + sha256(data).hexdigest(),
        "byte_length": str(len(data)),
        "media_type": "application/octet-stream",
        "digest_basis": basis,
    }


def _approval(**changes: object) -> DatasetApproval:
    """Build the signed approval of the test conversion.

    Parameters
    ----------
    **changes : object
        Fields that replace the approved values.

    Returns
    -------
    DatasetApproval
        Validated approval.
    """
    fields: dict[str, object] = {
        "source": _ref(_SOURCE),
        "target": _ref(_TARGET),
        "verdict": "lossless-verified",
        "conversion": _ref(_CONVERSION, "jcs_content"),
        "inventory": _ref(b"inventory", "jcs_content"),
        "manifest": _ref(b"manifest", "jcs_content"),
        "signature": _ref(b"signature"),
        "policy": _ref(b"policy", "jcs_content"),
        "evaluation_mode": "current",
        "evaluation_time": "2026-12-11T00:00:00Z",
        "current_eligibility": "eligible",
    }
    fields.update(changes)
    return DatasetApproval.model_validate(fields)


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[int]:
    """Save an actor-owned project in a private project root.

    Parameters
    ----------
    tmp_path : Path
        Private test directory.
    monkeypatch : pytest.MonkeyPatch
        Selects the project root for this test only.

    Yields
    ------
    int
        The saved revision.
    """
    monkeypatch.setenv("SC_NEUROCORE_STUDIO_PROJECT_ROOT", str((tmp_path / "projects").resolve()))
    saved = save_project(_PROJECT, {}, owner=_ACTOR, actor=_ACTOR, is_admin=False)
    yield int(saved["revision"])


def _publish(
    revision: int,
    approval: DatasetApproval | None = None,
    *,
    source_kind: EventRecordingKind = "aedat2",
) -> ProjectDataset:
    """Stage a bundle with the target recording and publish it.

    Parameters
    ----------
    revision : int
        Saved project revision.
    approval : DatasetApproval | None, default=None
        Approval to publish; the test approval by default.
    source_kind : EventRecordingKind, default="aedat2"
        Recording format the dataset records.

    Returns
    -------
    ProjectDataset
        The published dataset record.
    """
    selected = approval or _approval()
    with project_dataset_stage(_PROJECT, revision, actor=_ACTOR, is_admin=False) as stage:
        objects = stage.directory / "bundle" / "objects"
        objects.mkdir(parents=True)
        (objects / sha256(_TARGET).hexdigest()).write_bytes(_TARGET)
        return publish_project_dataset(
            _PROJECT,
            revision,
            actor=_ACTOR,
            is_admin=False,
            job_id=_JOB,
            source_kind=source_kind,
            approval=selected,
            stage=stage,
        )


def _dataset_dir(record: ProjectDataset) -> Path:
    """Locate the stored dataset directory of a published record.

    Parameters
    ----------
    record : ProjectDataset
        Published record.

    Returns
    -------
    Path
        Its directory in the project store.
    """
    root = Path(os.environ["SC_NEUROCORE_STUDIO_PROJECT_ROOT"])
    actor_key = sha256(_ACTOR.encode()).hexdigest()
    return root / _PROJECT / "datasets" / actor_key / record.dataset_id


def test_a_published_dataset_is_listed_selected_and_downloaded(project: int) -> None:
    """The stored recording verifies byte for byte before any download or export."""
    assert list_project_datasets(_PROJECT, _ACTOR, is_admin=False) == ()
    record = _publish(project)
    assert isinstance(record, ProjectDataset)
    assert record.revision == project and record.source_kind == "aedat2"
    (_dataset_dir(record).parent / "not-a-dataset").mkdir()
    assert list_project_datasets(_PROJECT, _ACTOR, is_admin=False) == (record,)
    assert _publish(project) == record
    selected = select_project_dataset_export(
        _PROJECT, _ACTOR, record.dataset_id, project, 1 << 20, is_admin=False
    )
    assert selected == record
    download = download_project_dataset(
        _PROJECT, _ACTOR, record.dataset_id, 1 << 20, is_admin=False
    )
    assert b"".join(download.chunks()) == _TARGET
    assert download.artifact.sha256 == sha256(_TARGET).hexdigest()


def test_an_nwb_dataset_is_selected_without_a_dvs_recording(project: int) -> None:
    """NWB unit imports carry no DVS recording, so selection checks the revision only."""
    record = _publish(project, source_kind="nwb")
    assert isinstance(record, ProjectDataset)
    for path in (_dataset_dir(record) / "bundle" / "objects").iterdir():
        path.unlink()
    assert (
        select_project_dataset_export(
            _PROJECT, _ACTOR, record.dataset_id, project, 1, is_admin=False
        )
        == record
    )


def test_republishing_a_different_record_for_the_same_conversion_conflicts(project: int) -> None:
    """One conversion on one revision has exactly one approved record."""
    _publish(project)
    with pytest.raises(DatasetStorageConflict, match="different approved record"):
        _publish(project, source_kind="nwb")


def test_a_project_that_changed_during_verification_is_not_published(project: int) -> None:
    """Publication requires the workspace identity observed when staging began."""
    with project_dataset_stage(_PROJECT, project, actor=_ACTOR, is_admin=False) as stage:
        (stage.directory / "bundle").mkdir()
        moved = dataclasses.replace(stage, workspace_inode=stage.workspace_inode + 1)
        with pytest.raises(DatasetStorageConflict, match="changed while verifying"):
            publish_project_dataset(
                _PROJECT,
                project,
                actor=_ACTOR,
                is_admin=False,
                job_id=_JOB,
                source_kind="aedat2",
                approval=_approval(),
                stage=moved,
            )


def test_a_newer_revision_and_foreign_actors_are_refused(project: int) -> None:
    """Staging binds the expected revision and the workspace owner."""
    save_project(
        _PROJECT,
        {"edited": True},
        expected_revision=project,
        owner=_ACTOR,
        actor=_ACTOR,
        is_admin=False,
    )
    with (
        pytest.raises(WorkspaceConflict),
        project_dataset_stage(_PROJECT, project, actor=_ACTOR, is_admin=False),
    ):
        pass
    with pytest.raises(KeyError):
        list_project_datasets(_PROJECT, "mallory", is_admin=False)
    for is_admin in (False, True):
        with pytest.raises(KeyError):
            list_project_datasets("Unknown session", _ACTOR, is_admin=is_admin)


def test_a_linked_workspace_is_not_trusted(project: int, tmp_path: Path) -> None:
    """A workspace replaced by a link is treated as absent."""
    root = Path(os.environ["SC_NEUROCORE_STUDIO_PROJECT_ROOT"])
    (root / _PROJECT).rename(tmp_path / "moved")
    (root / _PROJECT).symlink_to(tmp_path / "moved", target_is_directory=True)
    with pytest.raises(KeyError):
        list_project_datasets(_PROJECT, _ACTOR, is_admin=False)


def test_unknown_or_malformed_dataset_identities_are_not_found(project: int) -> None:
    """Selection requires a hexadecimal identity of an existing actor-owned dataset."""
    for identity in ("not-hex", "a" * 64):
        with pytest.raises(KeyError):
            select_project_dataset_export(_PROJECT, _ACTOR, identity, project, 1, is_admin=False)


@pytest.mark.parametrize(
    "damage",
    ["record-link", "record-size", "record-identity", "bundle-file"],
)
def test_a_damaged_record_is_unavailable(project: int, damage: str) -> None:
    """The server record must be a bounded ordinary file naming its own directory."""
    record = _publish(project)
    assert isinstance(record, ProjectDataset)
    directory = _dataset_dir(record)
    path = directory / "record.json"
    if damage == "record-link":
        path.rename(directory / "elsewhere.json")
        path.symlink_to(directory / "elsewhere.json")
    elif damage == "record-size":
        path.write_bytes(b" " * ((16 << 10) + 1))
    elif damage == "record-identity":
        path.write_text(record.model_copy(update={"dataset_id": "b" * 64}).model_dump_json())
    else:
        bundle = directory / "bundle"
        bundle.rename(directory / "old-bundle")
        bundle.write_bytes(b"not a directory")
    with pytest.raises(OSError):
        list_project_datasets(_PROJECT, _ACTOR, is_admin=False)


def test_selection_rechecks_the_saved_revision(project: int) -> None:
    """A record whose revision no longer matches the request conflicts."""
    record = _publish(project)
    assert isinstance(record, ProjectDataset)
    with pytest.raises(DatasetStorageConflict, match="no longer matches"):
        select_project_dataset_export(
            _PROJECT, _ACTOR, record.dataset_id, project + 1, 1 << 20, is_admin=False
        )


@pytest.mark.parametrize(
    ("content", "limit", "error"),
    [
        (_TARGET, 1, DatasetExportLimitExceeded),
        (_TARGET + b"!", 1 << 20, DatasetStorageConflict),
        (_TARGET[:-1] + b"?", 1 << 20, DatasetStorageConflict),
    ],
    ids=["limit", "length", "content"],
)
def test_the_stored_recording_must_match_its_approval(
    project: int, content: bytes, limit: int, error: type[Exception]
) -> None:
    """Export selection refuses an oversize, resized or altered stored recording."""
    record = _publish(project)
    assert isinstance(record, ProjectDataset)
    (_dataset_dir(record) / "bundle" / "objects" / sha256(_TARGET).hexdigest()).write_bytes(content)
    with pytest.raises(error):
        select_project_dataset_export(
            _PROJECT, _ACTOR, record.dataset_id, project, limit, is_admin=False
        )


_SELECT_FOR_EXPORT = """
import json, sys
from sc_neurocore.studio.workspace_datasets import (
    DatasetStorageConflict,
    select_project_dataset_export,
)
project, actor, dataset_id, revision = sys.argv[1:]
answer = "selected"
try:
    select_project_dataset_export(
        project, actor, dataset_id, int(revision), 1 << 20, is_admin=False
    )
except DatasetStorageConflict as error:
    answer = str(error)
print(json.dumps(answer))
"""


@pytest.mark.skipif(TRACER is None, reason=NO_TRACER)
def test_a_recording_that_ends_early_conflicts(project: int, tmp_path: Path) -> None:
    """A file that is cut after its first block was read is refused."""
    recording = bytes(range(256)) * 1024
    record = _publish(project, _approval(target=_ref(recording)))
    assert isinstance(record, ProjectDataset)
    stored = _dataset_dir(record) / "bundle" / "objects" / sha256(recording).hexdigest()
    stored.write_bytes(recording)
    done = run_with_a_pause(
        tmp_path,
        _SELECT_FOR_EXPORT,
        *(_PROJECT, _ACTOR, record.dataset_id, str(project)),
        calls="read",
        path=str(stored),
        meanwhile=lambda: os.truncate(stored, len(recording) // 2),
    )
    assert json.loads(done.stdout) == "The saved recording ended before its approved length."
    # The same file as it was approved is selected.
    stored.write_bytes(recording)
    select_project_dataset_export(
        _PROJECT, _ACTOR, record.dataset_id, project, 1 << 20, is_admin=False
    )


def test_a_target_without_raw_identity_or_ordinary_file_is_unavailable(project: int) -> None:
    """Downloads need a raw-byte target stored as an ordinary file."""
    jcs = _publish(project, _approval(target=_ref(_TARGET, "jcs_content")))
    assert isinstance(jcs, ProjectDataset)
    with pytest.raises(OSError, match="raw recording identity"):
        download_project_dataset(_PROJECT, _ACTOR, jcs.dataset_id, 1 << 20, is_admin=False)
    record = _publish(project, _approval(conversion=_ref(b"another conversion", "jcs_content")))
    assert isinstance(record, ProjectDataset)
    stored = _dataset_dir(record) / "bundle" / "objects" / sha256(_TARGET).hexdigest()
    stored.unlink()
    stored.mkdir()
    with pytest.raises(OSError, match="ordinary file"):
        download_project_dataset(_PROJECT, _ACTOR, record.dataset_id, 1 << 20, is_admin=False)


def test_storage_directories_must_be_ordinary(project: int) -> None:
    """A linked dataset directory is refused rather than followed."""
    record = _publish(project)
    assert isinstance(record, ProjectDataset)
    directory = _dataset_dir(record)
    directory.rename(directory.parent / "moved")
    directory.symlink_to(directory.parent / "moved", target_is_directory=True)
    with pytest.raises(OSError, match="storage is unavailable"):
        download_project_dataset(_PROJECT, _ACTOR, record.dataset_id, 1 << 20, is_admin=False)


def _job() -> StudioJobRecord:
    """Build a completed actor-owned AEDAT2 import with its verified package.

    Returns
    -------
    StudioJobRecord
        The job record.
    """
    package = b"verified import package"
    artifact = StudioJobArtifact(
        relative_path="recording.aedat2-import.zip",
        size_bytes=len(package),
        sha256=sha256(package).hexdigest(),
    )
    record = StudioJobRecord(
        job_id=_JOB,
        kind="analysis",
        owner=_ACTOR,
        request_id=None,
        status="completed",
        execution_model="process",
        created_at_utc="2026-12-11T00:00:00Z",
        result={
            "schema_version": "studio.recording.result.v1",
            "action": "import",
            "verified": True,
            "artifact_sha256": artifact.sha256,
            "artifact_bytes": artifact.size_bytes,
            "source_kind": "aedat2",
            "source_bytes": len(_SOURCE),
            "aedat2": {
                "conversion": _ref(_CONVERSION, "jcs_content"),
                "recording": _ref(_TARGET),
            },
        },
        artifacts=(artifact,),
        admission={
            "recording_action": "import",
            "recording_max_bytes": 1 << 20,
            "recording_source_sha256": sha256(_SOURCE).hexdigest(),
        },
    )
    return record


@pytest.fixture
def catalogue(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[dict[str, object]]:
    """Install the Bridge catalogue stand-in and select the approval catalogue.

    Parameters
    ----------
    tmp_path : Path
        Private test directory.
    monkeypatch : pytest.MonkeyPatch
        Restores the environment and ``sys.modules``.

    Returns
    -------
    list[dict[str, object]]
        Receives the keyword arguments of each staging call; a ``receipt`` entry
        placed first replaces the approval the stand-in returns.
    """
    calls: list[dict[str, object]] = []
    module = ModuleType("spike_format_bridge.bundle_catalogue")

    def stage(root: Path, **kwargs: object) -> dict[str, object]:
        """Write the approved target into the bundle and return the approval."""
        calls.append({"root": root, **kwargs})
        destination = kwargs["destination"]
        assert isinstance(destination, Path)
        (destination / "objects").mkdir(parents=True)
        (destination / "objects" / sha256(_TARGET).hexdigest()).write_bytes(_TARGET)
        receipt = calls[0].get("receipt")
        return dict(receipt) if isinstance(receipt, dict) else _approval().model_dump()

    vars(module).update(stage_approved_conversion=stage)
    monkeypatch.setitem(sys.modules, "spike_format_bridge.bundle_catalogue", module)
    approvals = tmp_path / "approvals"
    approvals.mkdir()
    monkeypatch.setenv(ROOT_ENV, str(approvals))
    monkeypatch.setenv(DIGEST_ENV, _CATALOGUE[7:])
    return calls


def _attach(revision: int, job: StudioJobRecord | None = None) -> ProjectDataset:
    """Attach a completed import to the saved revision.

    Parameters
    ----------
    revision : int
        Saved project revision.
    job : StudioJobRecord | None, default=None
        Job to attach; the completed AEDAT2 import by default.

    Returns
    -------
    ProjectDataset
        The published record.
    """
    return attach_recording_dataset(
        _PROJECT, revision, actor=_ACTOR, is_admin=False, job=job or _job()
    )


def test_an_approved_import_is_attached_and_listed(
    project: int, catalogue: list[dict[str, object]]
) -> None:
    """The Bridge stages the signed conversion and Studio publishes the exact match."""
    assert approved_datasets_available()
    record = _attach(project)
    assert list_project_datasets(_PROJECT, _ACTOR, is_admin=False) == (record,)
    (call,) = catalogue
    assert call["catalogue_digest"] == _CATALOGUE
    assert call["conversion_digest"] == _ref(_CONVERSION)["digest"]
    assert call["max_bytes"] == 1 << 20


def test_an_nwb_import_without_a_source_digest_is_attached(
    project: int, catalogue: list[dict[str, object]]
) -> None:
    """NWB unit imports may be admitted without a raw source digest."""
    job = _job()
    assert job.result is not None
    result = {**job.result, "source_kind": "nwb", "nwb": job.result["aedat2"]}
    package = b"verified import package"
    artifact = StudioJobArtifact(
        relative_path="recording.nwb-import.zip",
        size_bytes=len(package),
        sha256=sha256(package).hexdigest(),
    )
    admission = {key: value for key, value in job.admission.items() if "sha256" not in key}
    record = _attach(
        project,
        dataclasses.replace(_job(), result=result, artifacts=(artifact,), admission=admission),
    )
    assert record.source_kind == "nwb"


@pytest.mark.parametrize(
    "receipt",
    [
        {"conversion": _ref(b"other", "jcs_content")},
        {"target": _ref(b"other")},
        {"source": _ref(_SOURCE, "jcs_content")},
        {"source": _ref(_SOURCE + b"!")},
        {"source": _ref(b"x" * len(_SOURCE))},
        {"verdict": "loss-quantified"},
    ],
    ids=["conversion", "target", "basis", "length", "digest", "verdict"],
)
def test_a_signed_conversion_of_another_recording_is_refused(
    project: int, catalogue: list[dict[str, object]], receipt: dict[str, object]
) -> None:
    """Every identity in the signed approval must match the admitted import."""
    catalogue.append({"receipt": _approval(**receipt).model_dump()})
    with pytest.raises(ValueError, match="does not match the admitted recording"):
        _attach(project)
    assert list_project_datasets(_PROJECT, _ACTOR, is_admin=False) == ()


def test_a_job_without_its_conversion_cannot_be_attached(
    project: int, catalogue: list[dict[str, object]]
) -> None:
    """A completed import must report its conversion and target references."""
    selected = _job()
    assert selected.result is not None
    with pytest.raises(ValueError, match="completed event recording import"):
        _attach(
            project,
            dataclasses.replace(selected, result={**selected.result, "aedat2": "not a mapping"}),
        )


def test_only_an_actor_owned_completed_import_can_be_attached(
    project: int, catalogue: list[dict[str, object]]
) -> None:
    """The job's custody and completed download are checked before any staging."""
    job = _job()
    with pytest.raises(KeyError):
        _attach(project, dataclasses.replace(job, admission={}))
    with pytest.raises(KeyError):
        _attach(project, dataclasses.replace(job, owner="mallory"))
    with pytest.raises(StudioJobArtifactRefused):
        _attach(project, dataclasses.replace(job, status="running"))
    assert catalogue == []


def test_attachment_requires_the_configured_verifier(
    project: int, catalogue: list[dict[str, object]], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without the approval selection or the Bridge catalogue nothing is attached."""
    monkeypatch.setenv(DIGEST_ENV, "not a digest")
    assert not approved_datasets_available()
    with pytest.raises(DatasetApprovalUnavailable):
        _attach(project)
    monkeypatch.setenv(DIGEST_ENV, _CATALOGUE[7:])
    module = sys.modules["spike_format_bridge.bundle_catalogue"]
    monkeypatch.setattr(module, "stage_approved_conversion", None)
    assert not approved_datasets_available()
    with pytest.raises(DatasetApprovalUnavailable):
        _attach(project)
    monkeypatch.setitem(sys.modules, "spike_format_bridge.bundle_catalogue", None)
    assert not approved_datasets_available()
    with pytest.raises(DatasetApprovalUnavailable):
        _attach(project)


def test_a_completed_job_needs_a_matching_recording_output() -> None:
    """Only the declared output with the verified receipt's size and digest is served."""
    job = _job()
    assert job.result is not None
    other = StudioJobArtifact(
        relative_path="recording.aedat2-import.zip", size_bytes=1, sha256="0" * 64
    )
    with pytest.raises(StudioJobArtifactRefused, match="does not match its verified receipt"):
        recording_artifact_for(dataclasses.replace(job, artifacts=(other,)), _ACTOR)
    unrecognised = {**job.result, "source_kind": "slog"}
    with pytest.raises(StudioJobArtifactRefused, match="no completed download"):
        recording_artifact_for(dataclasses.replace(job, result=unrecognised), _ACTOR)


@pytest.mark.parametrize(
    ("admitted", "produced", "refused_for_format"),
    [("npy", "npz", True), ("npy", None, True), (None, "npy", True), ("npy", "npy", False)],
    ids=["another-format", "receipt-default", "admission-default", "same-format"],
)
def test_a_dataset_export_download_must_have_the_admitted_format(
    admitted: str | None, produced: str | None, refused_for_format: bool
) -> None:
    """An export job serves its archive only in the format its admission named.

    Parameters
    ----------
    admitted : str | None
        Export format in the job's admission; absent means ``npz``.
    produced : str | None
        Format the verified receipt records; absent means ``npz``.
    refused_for_format : bool
        Whether the two differ, so the download is refused before any output is matched.
    """
    job = _job()
    assert job.result is not None
    admission = {**job.admission, "recording_action": "dataset_export"}
    if admitted is not None:
        admission["recording_export_format"] = admitted
    receipt = {**job.result, "action": "dataset_export"}
    if produced is not None:
        receipt["format"] = produced
    export = dataclasses.replace(job, admission=admission, result=receipt)
    reason = (
        "export format does not match" if refused_for_format else "recording output does not match"
    )
    with pytest.raises(StudioJobArtifactRefused, match=reason):
        recording_artifact_for(export, _ACTOR)


@pytest.mark.parametrize(
    ("chunks", "message"),
    [
        ([_TARGET, b"!"], "exceeds its declared size"),
        ([_TARGET[:-1]], "failed integrity verification"),
        ([_TARGET[:-1] + b"?"], "failed integrity verification"),
    ],
    ids=["longer", "shorter", "altered"],
)
def test_a_spooled_download_must_match_its_manifest(chunks: list[bytes], message: str) -> None:
    """No byte is returned unless the complete stream has the declared size and digest."""
    artifact = StudioJobArtifact(
        relative_path="recording.slog", size_bytes=len(_TARGET), sha256=sha256(_TARGET).hexdigest()
    )
    with pytest.raises(StudioJobArtifactRefused, match=message):
        spool_verified_recording(artifact, iter(chunks), max_bytes=1 << 20)


def test_a_download_above_the_operator_limit_is_refused_before_reading() -> None:
    """A manifest larger than the download limit is refused without consuming the stream."""
    artifact = StudioJobArtifact(
        relative_path="recording.slog", size_bytes=len(_TARGET), sha256=sha256(_TARGET).hexdigest()
    )

    class Unread:
        """Iterator that fails if the stream is consumed."""

        def __iter__(self) -> "Unread":
            """Return this iterator."""
            return self

        def __next__(self) -> bytes:
            """Fail on the first read."""
            raise AssertionError("the stream must not be read")

    with pytest.raises(StudioJobArtifactRefused, match="exceeds its byte limit"):
        spool_verified_recording(artifact, Unread(), max_bytes=len(_TARGET) - 1)
