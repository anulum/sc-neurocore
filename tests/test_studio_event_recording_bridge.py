# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — event recording jobs against a typed Bridge boundary

"""Drive event recording previews and imports through deterministic Bridge modules.

The Spike Format Bridge is optional, so these tests install small modules at its
import names. The Spike Log closure staging, the archive and the result shape are
the real Studio code.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Callable, Iterator
from hashlib import sha256
from pathlib import Path
from types import ModuleType
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

import pytest

from threading import Event

from sc_neurocore.studio import event_recording, recording_job
from sc_neurocore.studio.event_recording import (
    EVENT_RECORDING_UNAVAILABLE,
    event_recording_available,
    run_event_recording,
)
from sc_neurocore.studio.platform.jobs_context import StudioJobContext
from sc_neurocore.studio.platform.jobs_models import (
    STUDIO_SEED_INPUT_DIR,
    StudioJobCancelled,
    StudioJobRefused,
)
from sc_neurocore.studio.platform.jobs_worker_refusals import (
    AEDAT2_IMPORT_REFUSED,
    NWB_UNAVAILABLE,
)
from sc_neurocore.studio.platform.storage_spike_log_worker_configuration import (
    BYTES_ENV,
    DIGEST_ENV,
    ROOT_ENV,
)
from sc_neurocore.studio.platform.recording_limits import RECORDING_SUFFIX, RecordingKind
from sc_neurocore.studio.recording_job import run_recording_job
from sc_neurocore.studio.recording_request import (
    EventRecordingKind,
    RecordingAction,
    RecordingRequest,
    RecordingTask,
)

_SOURCE_BYTES = b"original camera recording"
_SOURCE_SHA256 = sha256(_SOURCE_BYTES).hexdigest()
_OBJECT = b"resolver original"
_OBJECT_DIGEST = sha256(_OBJECT).hexdigest()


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


def _catalogue(root: Path, raw_sha256: str) -> str:
    """Build a one-entry Spike Log catalogue and return its digest.

    Parameters
    ----------
    root : pathlib.Path
        Catalogue directory to create.
    raw_sha256 : str
        Recording identity that selects the entry.

    Returns
    -------
    str
        Hex digest of ``catalogue.json``.
    """
    entry = root / raw_sha256
    (entry / "objects").mkdir(parents=True)
    names = ("manifest", "selection", "registry", "declaration", "limits", "wire_limits")
    controls = {name: _write_json(entry / f"{name}.json", {"input": name}) for name in names}
    (entry / "objects" / _OBJECT_DIGEST).write_bytes(_OBJECT)
    closure = _write_json(
        entry / "closure.json", {"controls": controls, "objects": {_OBJECT_DIGEST: _OBJECT_DIGEST}}
    )
    return _write_json(root / "catalogue.json", {raw_sha256: closure})


def _context(tmp_path: Path, *, cancelled: bool = False) -> StudioJobContext:
    """Return the real context of a running job with an empty work directory.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Private test directory.
    cancelled : bool
        Whether the manager has already requested cancellation.

    Returns
    -------
    StudioJobContext
        Context whose artifacts are confined to ``tmp_path / "job"``.
    """
    work = tmp_path / "job"
    work.mkdir(exist_ok=True)
    event = Event()
    if cancelled:
        event.set()
    return StudioJobContext(
        job_id="sj_1234567890abcdef",
        work_dir=work,
        cancel_event=event,
        max_artifact_bytes=1 << 20,
    )


@pytest.fixture
def environment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """Select a real Spike Log catalogue for the recording and clear the Bridge cache.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Private test directory.
    monkeypatch : pytest.MonkeyPatch
        Sets the operator environment for this test only.

    Yields
    ------
    pathlib.Path
        The staged source recording.
    """
    root = (tmp_path / "catalogue").resolve()
    monkeypatch.setenv(ROOT_ENV, str(root))
    monkeypatch.setenv(DIGEST_ENV, _catalogue(root, _SOURCE_SHA256))
    monkeypatch.setenv(BYTES_ENV, "65536")
    source = tmp_path / "source.bin"
    source.write_bytes(_SOURCE_BYTES)
    event_recording._bridge.cache_clear()
    yield source
    event_recording._bridge.cache_clear()


def _request(kind: RecordingKind, action: RecordingAction) -> RecordingRequest:
    """Build an admitted event recording request.

    Parameters
    ----------
    kind : RecordingKind
        Recording format.
    action : RecordingAction
        ``inspect`` or ``import``.

    Returns
    -------
    RecordingRequest
        Validated request for the staged source.
    """
    return RecordingRequest.model_validate(
        {
            "upload_id": "a" * 48,
            "source": {"kind": kind, "size": len(_SOURCE_BYTES), "sha256": _SOURCE_SHA256},
            "action": action,
        }
    )


def _install(monkeypatch: pytest.MonkeyPatch, kind: str, **members: object) -> ModuleType | None:
    """Install a Bridge ingestion module, or mark it as missing.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Restores ``sys.modules`` after the test.
    kind : str
        Event recording format whose module is replaced.
    **members : object
        Attributes of the module; none marks the module as not installed.

    Returns
    -------
    types.ModuleType or None
        The installed module, or None when it is marked missing.
    """
    name = f"spike_format_bridge.{kind}_ingestion"
    module = ModuleType(name) if members else None
    if module is not None:
        vars(module).update(members)
    monkeypatch.setitem(sys.modules, name, module)
    return module


def _importer(calls: list[dict[str, object]]) -> Callable[..., dict[str, object]]:
    """Return an importer that writes native and conversion outputs.

    Parameters
    ----------
    calls : list of dict
        Receives the keyword arguments of each call.

    Returns
    -------
    collections.abc.Callable
        Bridge-shaped import function.
    """

    def run(source: Path, **kwargs: object) -> dict[str, object]:
        """Write the two package roots and return the conversion summary."""
        calls.append({"source": source, **kwargs})
        output = kwargs["output"]
        assert isinstance(output, Path)
        authority = kwargs["authority"]
        assert isinstance(authority, Path)
        assert (authority / "objects" / _OBJECT_DIGEST).read_bytes() == _OBJECT
        (output / "native").mkdir()
        (output / "native" / "recording.slog").write_bytes(b"native spike log")
        (output / "conversion").mkdir()
        (output / "conversion" / "receipt.json").write_bytes(b"{}")
        return {"events": "3"}

    return run


def test_a_missing_bridge_module_is_unavailable_and_refused(
    environment: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A recording format without its installed module is advertised and run as unavailable."""
    _install(monkeypatch, "nwb")
    assert not event_recording_available("nwb")
    with pytest.raises(StudioJobRefused) as refused:
        run_event_recording(
            _context(tmp_path), environment, _request("nwb", "inspect"), "nwb", 1 << 20
        )
    assert str(refused.value) == EVENT_RECORDING_UNAVAILABLE["nwb"] == NWB_UNAVAILABLE


@pytest.mark.parametrize(
    "probe",
    [None, "not callable", lambda: False],
    ids=["no-probe", "not-callable", "probe-false"],
)
def test_probed_formats_need_a_true_availability_probe(
    environment: Path, monkeypatch: pytest.MonkeyPatch, probe: object
) -> None:
    """NWB and Prophesee HDF5 are available only when their own probe says so."""
    members: dict[str, object] = {
        "preview_nwb_units": lambda *a, **k: {},
        "import_nwb_units": lambda *a, **k: {},
    }
    if probe is not None:
        members["nwb_ingestion_available"] = probe
    _install(monkeypatch, "nwb", **members)
    assert not event_recording_available("nwb")


def test_a_module_without_both_entry_points_is_unavailable(
    environment: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A reader without its importer, or an importer that is not callable, is not offered."""
    _install(monkeypatch, "aedat4", preview_recording=lambda *a, **k: {}, import_recording=1)
    assert not event_recording_available("aedat4")


def test_unselected_preview_reads_the_source_without_evidence(
    environment: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """AEDAT4 inspection runs the Bridge preview directly and publishes nothing."""
    calls: list[dict[str, object]] = []

    def preview(source: Path, **kwargs: object) -> dict[str, object]:
        """Record the preview call and return a fixed summary."""
        calls.append({"source": source, **kwargs})
        return {"events": "5"}

    _install(monkeypatch, "aedat4", preview_recording=preview, import_recording=_importer([]))
    context = _context(tmp_path)
    result = run_event_recording(
        context, environment, _request("aedat4", "inspect"), "aedat4", 1 << 20
    )
    assert result == {"source_kind": "aedat4", "aedat4": {"events": "5"}}
    assert calls[0]["digest"] == "sha256:" + _SOURCE_SHA256
    assert calls[0]["maximum_bytes"] == 1 << 20
    assert calls[0]["checkpoint"] == context.check_cancelled
    assert context.artifacts == ()


def test_selected_preview_stages_the_evidence_and_publishes_nothing(
    environment: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """AEDAT2 inspection runs against the staged Spike Log closure."""
    calls: list[dict[str, object]] = []
    _install(
        monkeypatch,
        "aedat2",
        preview_selected_recording=_importer(calls),
        import_recording=_importer([]),
    )
    context = _context(tmp_path)
    result = run_event_recording(
        context, environment, _request("aedat2", "inspect"), "aedat2", 1 << 20
    )
    assert result == {"source_kind": "aedat2", "aedat2": {"events": "3"}}
    assert len(calls) == 1
    assert context.artifacts == ()


@pytest.mark.parametrize(
    ("kind", "members", "compressed"),
    [
        ("aedat2", ("preview_selected_recording", "import_recording"), True),
        ("nwb", ("preview_nwb_units", "import_nwb_units"), False),
    ],
)
def test_import_publishes_the_verified_package(
    environment: Path,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    kind: EventRecordingKind,
    members: tuple[str, str],
    compressed: bool,
) -> None:
    """An import archives the native and conversion roots and publishes their digest."""
    calls: list[dict[str, object]] = []
    extra: dict[str, object] = {"nwb_ingestion_available": lambda: True} if kind == "nwb" else {}
    _install(
        monkeypatch, kind, **{members[0]: _importer([]), members[1]: _importer(calls)}, **extra
    )
    context = _context(tmp_path)
    result = run_event_recording(context, environment, _request(kind, "import"), kind, 1 << 20)
    (published,) = context.artifacts
    artifact = context.recording_output_path(published.relative_path)
    data = artifact.read_bytes()
    assert result == {
        "source_kind": kind,
        kind: {"events": "3"},
        "verified": True,
        "artifact_bytes": len(data),
        "artifact_sha256": sha256(data).hexdigest(),
    }
    assert len(calls) == 1
    with ZipFile(artifact) as archive:
        assert sorted(archive.namelist()) == [
            "conversion/receipt.json",
            "native/recording.slog",
        ]
        expected = ZIP_DEFLATED if compressed else ZIP_STORED
        assert {info.compress_type for info in archive.infolist()} == {expected}


def test_a_failed_import_is_refused_with_its_format_message(
    environment: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A Bridge value error during import becomes the format's authored refusal."""

    def broken(source: Path, **kwargs: object) -> dict[str, object]:
        """Refuse the recording as the Bridge would."""
        raise ValueError("unsupported camera clock")

    _install(monkeypatch, "aedat2", preview_selected_recording=broken, import_recording=broken)
    context = _context(tmp_path)
    with pytest.raises(StudioJobRefused) as refused:
        run_event_recording(context, environment, _request("aedat2", "import"), "aedat2", 1 << 20)
    assert str(refused.value) == AEDAT2_IMPORT_REFUSED
    assert context.artifacts == ()


def _job_context(tmp_path: Path, kind: RecordingKind, data: bytes) -> StudioJobContext:
    """Stage an admitted seed and return the real job context that reads it.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Private job directory.
    kind : RecordingKind
        Recording format whose seed name is used.
    data : bytes
        Seed content.

    Returns
    -------
    StudioJobContext
        Context of a running job with that seed.
    """
    seeds = tmp_path / "job" / STUDIO_SEED_INPUT_DIR
    seeds.mkdir(parents=True)
    (seeds / f"recording{RECORDING_SUFFIX[kind]}").write_bytes(data)
    return StudioJobContext(
        job_id="sj_1234567890abcdef",
        work_dir=tmp_path / "job",
        cancel_event=Event(),
        max_artifact_bytes=1 << 20,
    )


def test_a_recording_job_runs_an_event_preview_with_its_receipt(
    environment: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The worker adds the event preview to the recording receipt."""
    _install(
        monkeypatch,
        "aedat4",
        preview_recording=lambda source, **kwargs: {"events": "5"},
        import_recording=_importer([]),
    )
    context = _job_context(tmp_path, "aedat4", _SOURCE_BYTES)
    task = RecordingTask(request=_request("aedat4", "inspect"), max_bytes=1 << 20)
    result = run_recording_job(context, task.model_dump(mode="json"))
    assert result == {
        "schema_version": "studio.recording.result.v1",
        "action": "inspect",
        "source_bytes": len(_SOURCE_BYTES),
        "source_kind": "aedat4",
        "aedat4": {"events": "5"},
    }


def test_a_recording_job_inspects_a_spike_log_in_its_scratch(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A Spike Log seed is inspected with a scratch beside the job outputs."""
    calls: list[dict[str, object]] = []

    def inspect(source: Path, **kwargs: object) -> dict[str, object]:
        """Record the inspection and return a fixed scope."""
        calls.append({"source": source, **kwargs})
        return {"scope": "common"}

    monkeypatch.setattr(recording_job, "inspect_spike_log", inspect)
    context = _job_context(tmp_path, "slog", _SOURCE_BYTES)
    request = RecordingRequest.model_validate(
        {
            "upload_id": "a" * 48,
            "source": {"kind": "slog", "size": len(_SOURCE_BYTES), "sha256": _SOURCE_SHA256},
            "action": "inspect",
        }
    )
    result = run_recording_job(
        context, RecordingTask(request=request, max_bytes=1 << 20).model_dump(mode="json")
    )
    assert result["source_kind"] == "slog" and result["spike_log"] == {"scope": "common"}
    assert calls[0]["declaration"] == request.source


def test_a_cancelled_job_stops_at_the_bridge_checkpoint(
    environment: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The Bridge receives the job's own cancellation checkpoint."""

    def preview(source: Path, **kwargs: object) -> dict[str, object]:
        """Call the checkpoint the job supplied."""
        checkpoint = kwargs["checkpoint"]
        assert callable(checkpoint)
        checkpoint()
        return {}

    _install(monkeypatch, "aedat4", preview_recording=preview, import_recording=_importer([]))
    context = _context(tmp_path, cancelled=True)
    with pytest.raises(StudioJobCancelled):
        run_event_recording(context, environment, _request("aedat4", "inspect"), "aedat4", 1 << 20)
