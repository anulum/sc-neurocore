# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Installed Studio export refusal checks

"""Run signed NPZ refusal checks in a dedicated pytest process with a live provider."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import sys
from threading import Event
from zipfile import BadZipFile, ZipFile

import pytest

from sc_neurocore.studio.platform.jobs_context import StudioJobContext
from sc_neurocore.studio.platform.jobs_models import StudioJobCancelled, StudioJobRefused
from sc_neurocore.studio.project_dataset_export import run_dataset_export
from sc_neurocore.studio.project_dataset_export_request import DATASET_EXPORT_ARTIFACT

_LIMIT = 256 << 20
_EVIDENCE = {
    "same-size": "Recording differs from provider target",
    "shorter": "Recording differs from provider target",
    "empty": "Empty dataset evidence member",
    "oversized": "exceeds its decoded byte budget",
    "missing": "Unexpected dataset evidence roots",
    "empty-root": "Missing dataset evidence members",
    "link": "Expected a regular dataset evidence member",
    "layout": "Invalid dataset evidence layout",
}
_ARCHIVE = {
    "missing": "member list changed",
    "extra": "member list changed",
    "duplicate": "member list changed",
    "edited": "member content changed",
    "empty": "member length changed",
    "broken": "BadZipFile",
    "cancel": "cancelled",
}


def _alter_evidence(root: Path, change: str) -> None:
    """Change only the provider's job-local output after directory publication."""
    if change in ("same-size", "shorter"):
        recording = root / "recording.npz"
        data = recording.read_bytes()
        assert len(data) > 1
        recording.write_bytes(
            bytes([data[0] ^ 1]) + data[1:] if change == "same-size" else data[:-1]
        )
        return
    conversion = root / "conversion"
    receipt = conversion / "complete.json"
    assert receipt.is_file()
    if change in ("empty", "oversized"):
        with receipt.open("wb") as stream:
            stream.truncate(0 if change == "empty" else 4 * _LIMIT + 1)
    elif change == "link":
        receipt.unlink()
        receipt.symlink_to("absent")
    else:
        shutil.rmtree(conversion)
        if change == "layout":
            conversion.write_bytes(b"invalid")
        if change == "empty-root":
            conversion.mkdir()


def _alter_zip(archive: Path, change: str, cancelled: Event) -> None:
    """Intervene after the ZIP closes and before the first verification read."""
    if change == "cancel":
        cancelled.set()
        return
    if change == "broken":
        archive.write_bytes(b"truncated")
        return
    with ZipFile(archive) as saved:
        members = {name: saved.read(name) for name in saved.namelist()}
    with ZipFile(archive, "w") as output:
        if change == "extra":
            output.writestr("extra", b"x")
        if change in ("missing", "duplicate"):
            del members["recording.npz"]
        if change == "edited":
            data = members["recording.npz"]
            members["recording.npz"] = bytes([data[0] ^ 1]) + data[1:]
        if change == "empty":
            members["recording.npz"] = b""
        for name, data in members.items():
            output.writestr(name, data)
        if change == "duplicate":
            name = next(iter(members))
            with pytest.warns(UserWarning, match="Duplicate name"):
                output.writestr(name, members[name])


@pytest.mark.parametrize(
    ("stage", "change", "reason"),
    [("evidence", key, value) for key, value in _EVIDENCE.items()]
    + [("archive", key, value) for key, value in _ARCHIVE.items()],
)
def test_failed_export_preserves_download(
    tmp_path: Path, stage: str, change: str, reason: str
) -> None:
    """Require the precise failure and preserve the previous download for every case."""
    approval = json.loads(Path(os.environ["STUDIO_TEST_APPROVAL"]).read_bytes())
    cancelled = Event()
    context = StudioJobContext(
        job_id="sj_1234567890abcdef",
        work_dir=tmp_path,
        cancel_event=cancelled,
        max_artifact_bytes=_LIMIT,
    )
    previous = context.recording_output_path(DATASET_EXPORT_ARTIFACT)
    previous.write_bytes(b"previous")
    payload = {
        "actor": "alice",
        "project": "Owned session",
        "dataset_id": "d" * 64,
        "revision": 1,
        "revision_digest": "sha256:" + "e" * 64,
        "approval": approval,
        "max_bytes": _LIMIT,
        "format": "npz",
    }
    armed = True
    changed = False

    def observe(event: str, args: tuple[object, ...]) -> None:
        """Synchronize the disk intervention without replacing the worker or provider."""
        nonlocal changed
        if not armed or changed or event not in ("open", "os.scandir", "os.listdir"):
            return
        if not isinstance(args[0], str):
            return
        path = Path(args[0])
        if path.parent.parent != tmp_path or not path.parent.name.startswith("dataset-export-"):
            return
        if (
            stage == "archive"
            and event == "open"
            and args[1] == "r"
            and path.name == DATASET_EXPORT_ARTIFACT
        ):
            changed = True
            _alter_zip(path, change, cancelled)
        if stage == "evidence" and event != "open" and path.name == "evidence":
            changed = True
            _alter_evidence(path, change)

    # Let Python trace the audit callback and the disk changes it triggers.
    vars(observe)["__cantrace__"] = True
    sys.addaudithook(observe)
    try:
        with pytest.raises(StudioJobCancelled if change == "cancel" else StudioJobRefused) as exc:
            run_dataset_export(context, payload)
    finally:
        armed = False
    assert changed and not context.artifacts, exc.value.__cause__
    cause = exc.value.__cause__
    if change == "broken":
        assert isinstance(cause, BadZipFile)
    elif change != "cancel":
        assert isinstance(cause, ValueError) and reason in str(cause)
    assert previous.read_bytes() == b"previous"
    assert list(tmp_path.iterdir()) == [previous]


@pytest.mark.parametrize("fmt", ["npz", "csv", "npy"])
def test_installed_provider_publishes_verified_download(tmp_path: Path, fmt: str) -> None:
    """Compare the new download to the conversion receipt and selected source approval."""
    from hashlib import sha256

    approval = json.loads(Path(os.environ["STUDIO_TEST_APPROVAL"]).read_bytes())
    context = StudioJobContext(
        job_id="sj_1234567890abcdef",
        work_dir=tmp_path,
        cancel_event=Event(),
        max_artifact_bytes=_LIMIT,
    )
    result = run_dataset_export(
        context,
        {
            "actor": "alice",
            "project": "Owned session",
            "dataset_id": "d" * 64,
            "revision": 1,
            "revision_digest": "sha256:" + "e" * 64,
            "approval": approval,
            "max_bytes": _LIMIT,
            "format": fmt,
        },
    )
    target = context.recording_output_path(DATASET_EXPORT_ARTIFACT)
    assert list(tmp_path.iterdir()) == [target]
    assert [entry.relative_path for entry in context.artifacts] == [DATASET_EXPORT_ARTIFACT]
    assert result["verified"] is True and result["format"] == fmt
    assert result["artifact_bytes"] == target.stat().st_size
    assert result["artifact_sha256"] == sha256(target.read_bytes()).hexdigest()
    receipt = result["export"]
    assert isinstance(receipt, dict) and receipt["verdict"] == "lossless-verified"
    assert receipt["source"] == approval["target"]
    with ZipFile(target) as archive:
        assert archive.testzip() is None
        assert len(archive.namelist()) == len(set(archive.namelist()))
        assert ("native-conversion/complete.json" in archive.namelist()) == (fmt != "npz")
        recording = archive.read(f"recording.{fmt}")
        assert receipt["target"]["digest"] == "sha256:" + sha256(recording).hexdigest()
        assert int(receipt["target"]["byte_length"]) == len(recording)
