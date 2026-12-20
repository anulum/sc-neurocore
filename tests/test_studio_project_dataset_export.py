# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — signed DVS dataset export job and project dataset routes

"""Run the DVS dataset export job and the dataset routes against typed stand-ins.

The Bridge's approved export is optional, so it is installed as a small module at
its import name. The export task, the Spike Log closure staging, the archive and
the route handlers are the real code; the routes use stand-ins for the storage
functions, which have their own tests.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Iterator
from hashlib import sha256
from pathlib import Path
from dataclasses import dataclass, field
from threading import Event
from types import ModuleType
from zipfile import ZipFile

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from sc_neurocore.studio.api import project_datasets
from sc_neurocore.studio.api.runtime import build_studio_api_context
from sc_neurocore.studio.platform import (
    storage_dataset_approval_configuration as approvals,
)
from sc_neurocore.studio.platform import (
    storage_spike_log_worker_configuration as spike_log,
)
from sc_neurocore.studio.platform.jobs_context import StudioJobContext
from sc_neurocore.studio.platform.jobs_models import (
    StudioJobArtifact,
    StudioJobRecord,
    StudioJobRefused,
)
from sc_neurocore.studio.platform.recording_artifact import (
    RecordingArtifact,
    spool_verified_recording,
)
from sc_neurocore.studio.platform.settings import StudioRuntimeSettings
from sc_neurocore.studio.project_dataset_approval import DatasetApprovalUnavailable
from sc_neurocore.studio.project_dataset_export import dataset_export_available, run_dataset_export
from sc_neurocore.studio.platform.storage_named_tasks import resolve_named_studio_task
from sc_neurocore.studio.project_dataset_export_request import (
    DATASET_EXPORT_ARTIFACT,
    DATASET_EXPORT_NAMED_TASK,
    DATASET_EXPORT_ROUTE,
    DATASET_EXPORT_TASK_PATH,
    DatasetExportTask,
)
from sc_neurocore.studio.project_dataset_record import DatasetApproval, ProjectDataset
from sc_neurocore.studio.recording_request import EventRecordingKind
from sc_neurocore.studio.workspace_datasets import (
    DatasetExportLimitExceeded,
    DatasetStorageConflict,
)
from sc_neurocore.studio.workspace_store import WorkspaceConflict

_SOURCE = b"original camera recording"
_TARGET = b"approved spike log recording"
_OBJECT = b"resolver original"
_DATASET = "d" * 64


def _ref(data: bytes, basis: str = "raw_bytes") -> dict[str, str]:
    """Describe exact bytes as a Bridge content reference.

    Parameters
    ----------
    data : bytes
        Referenced content.
    basis : str
        Digest basis named by the reference.

    Returns
    -------
    dict of str to str
        Content reference fields.
    """
    return {
        "digest": "sha256:" + sha256(data).hexdigest(),
        "byte_length": str(len(data)),
        "media_type": "application/octet-stream",
        "digest_basis": basis,
    }


_APPROVAL = DatasetApproval.model_validate(
    {
        "source": _ref(_SOURCE),
        "target": _ref(_TARGET),
        "verdict": "lossless-verified",
        "conversion": _ref(b"conversion", "jcs_content"),
        "inventory": _ref(b"inventory", "jcs_content"),
        "manifest": _ref(b"manifest", "jcs_content"),
        "signature": _ref(b"signature"),
        "policy": _ref(b"policy", "jcs_content"),
        "evaluation_mode": "current",
        "evaluation_time": "2026-12-11T00:00:00Z",
        "current_eligibility": "eligible",
    }
)


def _task(export_format: str = "npz", **changes: object) -> dict[str, object]:
    """Build an admitted export task payload.

    Parameters
    ----------
    export_format : str
        Requested export format.
    **changes : object
        Fields that replace the admitted values.

    Returns
    -------
    dict of str to object
        JSON task payload.
    """
    payload: dict[str, object] = {
        "actor": "alice",
        "project": "Owned session",
        "dataset_id": _DATASET,
        "revision": 1,
        "revision_digest": "sha256:" + "e" * 64,
        "approval": _APPROVAL.model_dump(mode="json"),
        "max_bytes": 1 << 20,
        "format": export_format,
    }
    payload.update(changes)
    return payload


def _unused_stage(root: Path, **kwargs: object) -> dict[str, object]:
    """Stand in for the Bridge catalogue stage, which export availability only probes.

    Parameters
    ----------
    root : pathlib.Path
        Approval catalogue root.
    **kwargs : object
        Staging arguments.

    Returns
    -------
    dict of str to object
        An empty receipt.
    """
    return {}


def _write_json(path: Path, document: object) -> str:
    """Write exact JSON bytes and return their SHA-256.

    Parameters
    ----------
    path : pathlib.Path
        Destination file.
    document : object
        JSON value to serialise.

    Returns
    -------
    str
        Hex digest of the bytes written.
    """
    data = json.dumps(document, sort_keys=True).encode()
    path.write_bytes(data)
    return sha256(data).hexdigest()


def _context(tmp_path: Path) -> StudioJobContext:
    """Return the real context of a running job with an empty work directory.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Private test directory.

    Returns
    -------
    StudioJobContext
        Context whose artifacts are confined to ``tmp_path / "job"``.
    """
    work = tmp_path / "job"
    work.mkdir(exist_ok=True)
    return StudioJobContext(
        job_id="sj_1234567890abcdef",
        work_dir=work,
        cancel_event=Event(),
        max_artifact_bytes=1 << 20,
    )


@pytest.fixture
def bridge(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[list[object]]:
    """Select the operator inputs and install the Bridge export stand-ins.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Private test directory.
    monkeypatch : pytest.MonkeyPatch
        Restores the environment and ``sys.modules``.

    Yields
    ------
    list of object
        Receives each selected conversion; a ``source_approval`` mapping placed
        first replaces the approval the export reports.
    """
    calls: list[object] = []
    approvals_root = (tmp_path / "approvals").resolve()
    approvals_root.mkdir()
    monkeypatch.setenv(approvals.ROOT_ENV, str(approvals_root))
    monkeypatch.setenv(approvals.DIGEST_ENV, "c" * 64)
    raw = sha256(_SOURCE).hexdigest()
    root = (tmp_path / "spike-log").resolve()
    entry = root / raw
    (entry / "objects").mkdir(parents=True)
    names = ("manifest", "selection", "registry", "declaration", "limits", "wire_limits")
    controls = {name: _write_json(entry / f"{name}.json", {"input": name}) for name in names}
    digest = sha256(_OBJECT).hexdigest()
    (entry / "objects" / digest).write_bytes(_OBJECT)
    closure = _write_json(
        entry / "closure.json", {"controls": controls, "objects": {digest: digest}}
    )
    monkeypatch.setenv(spike_log.ROOT_ENV, str(root))
    monkeypatch.setenv(spike_log.DIGEST_ENV, _write_json(root / "catalogue.json", {raw: closure}))
    monkeypatch.setenv(spike_log.BYTES_ENV, "65536")
    catalogue = ModuleType("spike_format_bridge.bundle_catalogue")
    vars(catalogue).update(stage_approved_conversion=_unused_stage)
    module = ModuleType("spike_format_bridge.approved_dvs_export")

    def choose(*arguments: object) -> tuple[object, ...]:
        """Return the exact selection Studio passed."""
        calls.append(arguments)
        return arguments

    def export(selected: object, destination: Path, **kwargs: object) -> dict[str, object]:
        """Write the export evidence roots and report the source approval."""
        destination.mkdir()
        export_format = kwargs["format"]
        (destination / f"recording.{export_format}").write_bytes(b"events")
        (destination / "conversion").mkdir()
        (destination / "conversion" / "receipt.json").write_bytes(b"{}")
        (destination / "source-approval").mkdir()
        (destination / "source-approval" / "receipt.json").write_bytes(b"approval")
        if export_format != "npz":
            (destination / "native-conversion").mkdir()
            (destination / "native-conversion" / "receipt.json").write_bytes(b"{}")
        reported = calls[0] if isinstance(calls[0], dict) else _APPROVAL.model_dump()
        return {"events": "3", "target": _ref(b"events"), "source_approval": reported}

    vars(module).update(ApprovedDvsExport=choose, export_approved_dvs=export)
    monkeypatch.setitem(sys.modules, "spike_format_bridge.bundle_catalogue", catalogue)
    monkeypatch.setitem(sys.modules, "spike_format_bridge.approved_dvs_export", module)
    yield calls


@pytest.mark.parametrize("export_format", ["npz", "csv"])
def test_an_approved_dataset_is_exported_as_one_verified_archive(
    bridge: list[object], tmp_path: Path, export_format: str
) -> None:
    """The export publishes its evidence roots and the admitted dataset identity."""
    assert dataset_export_available()
    context = _context(tmp_path)
    result = run_dataset_export(context, _task(export_format))
    archive = context.recording_output_path(DATASET_EXPORT_ARTIFACT)
    data = archive.read_bytes()
    assert [artifact.relative_path for artifact in context.artifacts] == [DATASET_EXPORT_ARTIFACT]
    assert result == {
        "schema_version": "studio.recording.result.v1",
        "action": "dataset_export",
        "verified": True,
        "artifact_bytes": len(data),
        "artifact_sha256": sha256(data).hexdigest(),
        "dataset_id": _DATASET,
        "revision": 1,
        "revision_digest": "sha256:" + "e" * 64,
        "format": export_format,
        "export": {"events": "3", "target": _ref(b"events")},
    }
    roots = {name.split("/")[0] for name in ZipFile(archive).namelist()}
    expected = {f"recording.{export_format}", "conversion", "source-approval"}
    assert roots == (expected if export_format == "npz" else expected | {"native-conversion"})
    (selection,) = bridge
    assert isinstance(selection, tuple)
    assert selection[1] == "sha256:" + "c" * 64
    assert selection[2:5] == (
        _APPROVAL.conversion.digest,
        _APPROVAL.inventory.digest,
        _APPROVAL.target.digest,
    )


def test_a_changed_source_approval_is_refused(bridge: list[object], tmp_path: Path) -> None:
    """The export must report the same approval Studio admitted."""
    changed = _APPROVAL.model_copy(update={"evaluation_mode": "historical"})
    bridge.append(changed.model_dump())
    context = _context(tmp_path)
    with pytest.raises(StudioJobRefused, match="could not be exported"):
        run_dataset_export(context, _task())
    assert context.artifacts == ()
    assert not context.recording_output_path(DATASET_EXPORT_ARTIFACT).exists()


def test_export_without_the_bridge_or_its_inputs_is_unavailable(
    bridge: list[object], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Availability needs the approval selection, the authority and both export calls."""
    module = sys.modules["spike_format_bridge.approved_dvs_export"]
    monkeypatch.setattr(module, "export_approved_dvs", None)
    assert not dataset_export_available()
    monkeypatch.delenv(spike_log.BYTES_ENV)
    assert not dataset_export_available()
    monkeypatch.setitem(sys.modules, "spike_format_bridge.approved_dvs_export", None)
    assert not dataset_export_available()
    with pytest.raises(StudioJobRefused, match="could not be exported"):
        run_dataset_export(_context(tmp_path), _task())
    monkeypatch.delenv(approvals.ROOT_ENV)
    assert not dataset_export_available()


def test_the_task_requires_an_exact_approved_recording_within_budget() -> None:
    """Admission binds the target digest and refuses lossy or oversize recordings."""
    task = DatasetExportTask.model_validate(_task("npy"))
    assert task.admission() == {
        "recording_action": "dataset_export",
        "recording_export_format": "npy",
        "recording_max_bytes": 1 << 20,
        "recording_source_sha256": sha256(_TARGET).hexdigest(),
    }
    with pytest.raises(ValueError, match="approved exact recording"):
        DatasetExportTask.model_validate(_task(max_bytes=len(_TARGET) - 1))


def _record(source_kind: EventRecordingKind = "aedat2") -> ProjectDataset:
    """Build a stored dataset record.

    Parameters
    ----------
    source_kind : EventRecordingKind
        Event recording format of the dataset.

    Returns
    -------
    ProjectDataset
        Record of the test dataset.
    """
    return ProjectDataset(
        dataset_id=_DATASET,
        project="Owned session",
        revision=1,
        revision_digest="sha256:" + "e" * 64,
        job_id="sj_0123456789abcdef",
        source_kind=source_kind,
        artifact=_APPROVAL,
    )


@dataclass
class _Routes:
    """Client of the dataset router and the outcomes its stand-ins return."""

    client: TestClient
    errors: dict[str, Exception] = field(default_factory=dict)
    available: bool = True
    selected: ProjectDataset = field(default_factory=_record)
    submitted: dict[str, object] = field(default_factory=dict)

    def outcome(self, name: str) -> None:
        """Raise the error configured for one storage call.

        Parameters
        ----------
        name : str
            Storage call being made.
        """
        error = self.errors.get(name)
        if error is not None:
            raise error


def _submitted_record(owner: str) -> StudioJobRecord:
    """Return the public record of an accepted export job.

    Parameters
    ----------
    owner : str
        Actor who submitted the job.

    Returns
    -------
    StudioJobRecord
        Pending job record.
    """
    return StudioJobRecord(
        job_id="sj_fedcba9876543210",
        kind="analysis",
        owner=owner,
        request_id=None,
        status="pending",
        execution_model="process",
        created_at_utc="2026-12-11T00:00:00Z",
    )


@pytest.fixture
def routes(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[_Routes]:
    """Serve the dataset router over the real API context with storage stand-ins.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Replaces the storage functions and the job service calls the handlers make.
    tmp_path : pathlib.Path
        Private project, job and audit storage of the real context.

    Yields
    ------
    _Routes
        The client and the configurable outcomes.
    """
    monkeypatch.setenv("SC_NEUROCORE_STUDIO_PROJECT_ROOT", str(tmp_path / "projects"))
    app = FastAPI()
    settings = StudioRuntimeSettings(
        job_root_path=str(tmp_path / "jobs"), audit_log_path=str(tmp_path / "audit.jsonl")
    )
    context = build_studio_api_context(app, settings)
    app.include_router(project_datasets.build_project_dataset_router(context))
    with TestClient(app) as client:
        state = _Routes(client)

        def attach(*args: object, **kwargs: object) -> ProjectDataset:
            """Return the stored record or the configured error."""
            state.outcome("attach")
            return _record()

        def listed(*args: object, **kwargs: object) -> tuple[ProjectDataset, ...]:
            """Return the actor's records or the configured error."""
            state.outcome("list")
            return (_record(),)

        def select(*args: object, **kwargs: object) -> ProjectDataset:
            """Return the selected record or the configured error."""
            state.outcome("select")
            return state.selected

        def download(*args: object, **kwargs: object) -> RecordingArtifact:
            """Return a verified snapshot of the stored recording."""
            state.outcome("download")
            artifact = StudioJobArtifact(
                relative_path="recording.slog",
                size_bytes=len(_TARGET),
                sha256=sha256(_TARGET).hexdigest(),
            )
            return spool_verified_recording(artifact, iter([_TARGET]), max_bytes=1 << 20)

        def submit(**kwargs: object) -> StudioJobRecord:
            """Accept the export task."""
            state.submitted = kwargs
            owner = kwargs["owner"]
            assert isinstance(owner, str)
            return _submitted_record(owner)

        monkeypatch.setattr(project_datasets, "_project_access", lambda request: ("alice", False))
        monkeypatch.setattr(project_datasets, "attach_recording_dataset", attach)
        monkeypatch.setattr(project_datasets, "list_project_datasets", listed)
        monkeypatch.setattr(project_datasets, "select_project_dataset_export", select)
        monkeypatch.setattr(project_datasets, "download_project_dataset", download)
        monkeypatch.setattr(project_datasets, "dataset_export_available", lambda: state.available)
        monkeypatch.setattr(context.studio_job_manager, "record", lambda job_id: job_id)
        monkeypatch.setattr(context.studio_job_manager, "submit_process_task", submit)
        yield state


_COLLECTION = "/api/project/Owned%20session/datasets"
_DATASET_ROUTE = f"{_COLLECTION}/{_DATASET}"


def test_the_routes_attach_list_download_and_submit_an_export(routes: _Routes) -> None:
    """Each route returns its stored result through the job service."""
    client = routes.client
    expected = _record().model_dump(mode="json")
    attached = client.post(
        _COLLECTION, json={"job_id": "sj_0123456789abcdef", "expected_revision": 1}
    )
    assert (attached.status_code, attached.json()) == (200, expected)
    listed = client.get(_COLLECTION)
    assert (listed.status_code, listed.json()) == (200, [expected])
    recording = client.get(f"{_DATASET_ROUTE}/recording")
    assert recording.status_code == 200 and recording.content == _TARGET
    assert recording.headers["x-studio-artifact-sha256"] == sha256(_TARGET).hexdigest()
    exported = client.post(
        f"{_DATASET_ROUTE}/export", json={"expected_revision": 1, "format": "npy"}
    )
    assert exported.status_code == 202
    assert exported.json()["job_id"] == "sj_fedcba9876543210"
    submitted = routes.submitted
    assert submitted["task_path"] == DATASET_EXPORT_TASK_PATH
    assert submitted["owner"] == "alice" and submitted["kind"] == "analysis"
    admission = submitted["admission"]
    assert isinstance(admission, dict) and admission["recording_export_format"] == "npy"


@pytest.mark.parametrize(
    ("error", "status"),
    [
        (KeyError("x"), 404),
        (PermissionError("x"), 404),
        (WorkspaceConflict(expected=1, actual=2), 409),
        (DatasetStorageConflict("x"), 409),
        (DatasetExportLimitExceeded("x"), 413),
        (DatasetApprovalUnavailable("x"), 503),
        (OSError("x"), 503),
        (ValueError("x"), 422),
    ],
    ids=["key", "permission", "workspace", "storage", "limit", "verifier", "os", "value"],
)
def test_each_storage_failure_has_its_public_status(
    routes: _Routes, error: Exception, status: int
) -> None:
    """Every route maps the same storage and policy failures to the same status."""
    client = routes.client
    routes.errors.update(attach=error, list=error, download=error, select=error)
    responses = [
        client.post(_COLLECTION, json={"job_id": "sj_0123456789abcdef", "expected_revision": 1}),
        client.get(_COLLECTION),
        client.get(f"{_DATASET_ROUTE}/recording"),
        client.post(f"{_DATASET_ROUTE}/export", json={"expected_revision": 1, "format": "csv"}),
    ]
    assert [response.status_code for response in responses] == [status] * 4


def test_export_is_refused_when_unavailable_or_for_nwb_units(routes: _Routes) -> None:
    """Export needs the installed verifier and a dataset with a DVS recording."""
    client = routes.client
    routes.available = False
    body = {"expected_revision": 1, "format": "npz"}
    assert client.post(f"{_DATASET_ROUTE}/export", json=body).status_code == 503
    routes.available = True
    routes.selected = _record("nwb")
    nwb = client.post(f"{_DATASET_ROUTE}/export", json=body)
    assert (nwb.status_code, nwb.json()) == (
        422,
        {"detail": "The selected dataset has no DVS export."},
    )
    assert routes.submitted == {}


def test_the_named_export_task_binds_actor_route_and_admission() -> None:
    """The storage authority accepts only the actor's export with its own admission."""
    task = resolve_named_studio_task(
        DATASET_EXPORT_NAMED_TASK, authorized_route=DATASET_EXPORT_ROUTE
    )
    payload = _task()
    admission = DatasetExportTask.model_validate(payload).admission()
    task.validate_admission(
        authorized_route=DATASET_EXPORT_ROUTE,
        payload=payload,
        admission=admission,
        requester="alice",
    )
    for route, requester, bound in (
        (DATASET_EXPORT_ROUTE, "mallory", admission),
        (DATASET_EXPORT_ROUTE, "alice", {**admission, "recording_max_bytes": 1}),
        ("/api/recordings/jobs", "alice", admission),
    ):
        with pytest.raises(StudioJobRefused, match="dataset export identity"):
            task.validate_admission(
                authorized_route=route, payload=payload, admission=bound, requester=requester
            )
