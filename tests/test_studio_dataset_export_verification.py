# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Dataset export evidence and archive verification on real trees

"""Every refusal of the dataset export's verification, driven by a real evidence tree and ZIP.

The provider that writes the evidence is optional and absent from the test environment, so
the evidence here is written the way it lays out its output, and the archive is packed by
the production archiver; the alterations are those of the release acceptance suite.
"""

from __future__ import annotations

import shutil
from collections.abc import Callable
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from threading import Event
from zipfile import ZipFile

import numpy as np
import pytest

from sc_neurocore.studio.platform.jobs_context import StudioJobContext
from sc_neurocore.studio.platform.recording_archive import archive_recording
from sc_neurocore.studio.project_dataset_export import (
    inventory_dataset_evidence,
    require_provider_target,
    verify_dataset_archive,
)
from sc_neurocore.studio.project_dataset_record import DatasetBlobRef

ROOTS = ("recording.npz", "conversion", "source-approval")
LIMIT = 1 << 20


def _checkpoint(tmp_path: Path) -> Callable[[], None]:
    """Return a real job context's cancellation check.

    Parameters
    ----------
    tmp_path : Path
        The job's private work directory.

    Returns
    -------
    callable
        The context's ``check_cancelled``.
    """
    context = StudioJobContext(
        job_id="sj_0123456789abcdef",
        work_dir=tmp_path / "job",
        cancel_event=Event(),
        max_artifact_bytes=LIMIT,
    )
    return context.check_cancelled


def _evidence(tmp_path: Path) -> Path:
    """Write a well-formed evidence tree with a real NumPy recording.

    Parameters
    ----------
    tmp_path : Path
        The case's private directory.

    Returns
    -------
    Path
        The evidence directory.
    """
    evidence = tmp_path / "evidence"
    (evidence / "conversion").mkdir(parents=True)
    (evidence / "source-approval").mkdir()
    recording = BytesIO()
    np.savez(recording, t=np.arange(8, dtype=np.int64), x=np.arange(8, dtype=np.int16) % 4)
    (evidence / "recording.npz").write_bytes(recording.getvalue())
    (evidence / "conversion" / "complete.json").write_text('{"complete": true}\n')
    (evidence / "source-approval" / "approval.json").write_text('{"approved": true}\n')
    return evidence


def test_a_well_formed_tree_is_inventoried_by_name_length_and_digest(tmp_path: Path) -> None:
    """Record every member of a well-formed tree with its exact length and SHA-256."""
    evidence = _evidence(tmp_path)
    inventory = inventory_dataset_evidence(evidence, ROOTS, LIMIT, _checkpoint(tmp_path))
    names = ("recording.npz", "conversion/complete.json", "source-approval/approval.json")
    assert set(inventory) == set(names)
    for name in names:
        data = (evidence / name).read_bytes()
        assert inventory[name] == (len(data), sha256(data).digest())


def _empty_member(evidence: Path) -> None:
    (evidence / "conversion" / "complete.json").write_bytes(b"")


def _missing_root(evidence: Path) -> None:
    shutil.rmtree(evidence / "conversion")


def _extra_root(evidence: Path) -> None:
    (evidence / "extra").mkdir()


def _directory_recording(evidence: Path) -> None:
    (evidence / "recording.npz").unlink()
    (evidence / "recording.npz").mkdir()


def _file_root(evidence: Path) -> None:
    shutil.rmtree(evidence / "conversion")
    (evidence / "conversion").write_bytes(b"invalid")


def _member_link(evidence: Path) -> None:
    (evidence / "conversion" / "complete.json").unlink()
    (evidence / "conversion" / "complete.json").symlink_to("absent")


def _empty_root(evidence: Path) -> None:
    shutil.rmtree(evidence / "conversion")
    (evidence / "conversion").mkdir()


@pytest.mark.parametrize(
    ("alter", "reason"),
    [
        (_empty_member, "Empty dataset evidence member"),
        (_missing_root, "Unexpected dataset evidence roots"),
        (_extra_root, "Unexpected dataset evidence roots"),
        (_directory_recording, "Invalid dataset evidence layout"),
        (_file_root, "Invalid dataset evidence layout"),
        (_member_link, "Expected a regular dataset evidence member"),
        (_empty_root, "Missing dataset evidence members"),
    ],
    ids=[
        "empty-member",
        "missing-root",
        "extra-root",
        "directory-recording",
        "file-root",
        "member-link",
        "empty-root",
    ],
)
def test_an_altered_evidence_tree_is_refused(
    tmp_path: Path, alter: Callable[[Path], None], reason: str
) -> None:
    """Refuse each alteration of the provider's tree with its own reason.

    Parameters
    ----------
    tmp_path : Path
        The case's private directory.
    alter : callable
        The change made to the well-formed tree on disk.
    reason : str
        The refusal the inventory states.
    """
    evidence = _evidence(tmp_path)
    alter(evidence)
    with pytest.raises(ValueError, match=reason):
        inventory_dataset_evidence(evidence, ROOTS, LIMIT, _checkpoint(tmp_path))


def test_evidence_behind_a_link_is_refused(tmp_path: Path) -> None:
    """Refuse an evidence directory reached through a symbolic link."""
    evidence = _evidence(tmp_path)
    link = tmp_path / "linked"
    link.symlink_to(evidence, target_is_directory=True)
    with pytest.raises(ValueError, match="Unexpected dataset evidence roots"):
        inventory_dataset_evidence(link, ROOTS, LIMIT, _checkpoint(tmp_path))


def test_evidence_over_its_decoded_budget_is_refused(tmp_path: Path) -> None:
    """Refuse a tree whose members together exceed the decoded byte budget by one byte."""
    evidence = _evidence(tmp_path)
    total = sum(path.stat().st_size for path in evidence.rglob("*") if path.is_file())
    with pytest.raises(ValueError, match="exceeds its decoded byte budget"):
        inventory_dataset_evidence(evidence, ROOTS, total - 1, _checkpoint(tmp_path))
    assert len(inventory_dataset_evidence(evidence, ROOTS, total, _checkpoint(tmp_path))) == 3


def _target(inventory: dict[str, tuple[int, bytes]], **changes: str) -> DatasetBlobRef:
    """Return the provider's declaration of the written recording, with ``changes`` applied.

    Parameters
    ----------
    inventory : dict
        The tree's inventory.
    **changes : str
        Fields of the declaration to replace.

    Returns
    -------
    DatasetBlobRef
        The declaration.
    """
    length, digest = inventory["recording.npz"]
    fields = {
        "digest": "sha256:" + digest.hex(),
        "byte_length": str(length),
        "media_type": "application/x-npz",
        "digest_basis": "raw_bytes",
        **changes,
    }
    return DatasetBlobRef.model_validate(fields)


def test_only_the_exact_declared_recording_satisfies_the_provider_target(tmp_path: Path) -> None:
    """Accept the exact declaration and refuse each field that differs from the written bytes."""
    evidence = _evidence(tmp_path)
    inventory = inventory_dataset_evidence(evidence, ROOTS, LIMIT, _checkpoint(tmp_path))
    require_provider_target(_target(inventory), inventory, "recording.npz")
    length, digest = inventory["recording.npz"]
    for changes in (
        {"byte_length": str(length - 1)},
        {"digest": "sha256:" + bytes([digest[0] ^ 1]).hex() + digest[1:].hex()},
        {"digest_basis": "jcs_content"},
    ):
        with pytest.raises(ValueError, match="Recording differs from provider target"):
            require_provider_target(_target(inventory, **changes), inventory, "recording.npz")


def _packed(tmp_path: Path) -> tuple[Path, dict[str, tuple[int, bytes]]]:
    """Pack a well-formed tree with the production archiver.

    Parameters
    ----------
    tmp_path : Path
        The case's private directory.

    Returns
    -------
    tuple of Path and dict
        The closed archive and the tree's inventory.
    """
    evidence = _evidence(tmp_path)
    checkpoint = _checkpoint(tmp_path)
    inventory = inventory_dataset_evidence(evidence, ROOTS, LIMIT, checkpoint)
    archive = tmp_path / "dataset.zip"
    archive_recording(
        evidence,
        archive,
        LIMIT,
        checkpoint,
        roots=ROOTS,
        compressed=True,
        max_uncompressed_bytes=2 * LIMIT,
    )
    return archive, inventory


def _rewrite(archive: Path, change: str) -> None:
    """Rewrite the closed archive with one change, as a tampered download would carry it.

    Parameters
    ----------
    archive : Path
        The closed archive.
    change : str
        ``missing``, ``extra``, ``duplicate``, ``doubled``, ``renamed``, ``edited`` or
        ``emptied``.
    """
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
        if change == "emptied":
            members["recording.npz"] = b""
        if change == "renamed":
            members["recording.npy"] = members.pop("recording.npz")
        for name, data in members.items():
            output.writestr(name, data)
        if change in ("duplicate", "doubled"):
            name = next(iter(members))
            with pytest.warns(UserWarning, match="Duplicate name"):
                output.writestr(name, members[name])


def test_the_packed_archive_verifies_against_its_inventory(tmp_path: Path) -> None:
    """Verify an archive the production archiver packed from the inventoried tree."""
    archive, inventory = _packed(tmp_path)
    verify_dataset_archive(archive, inventory, _checkpoint(tmp_path))


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ("missing", "member list changed"),
        ("extra", "member list changed"),
        ("duplicate", "member list changed"),
        ("renamed", "member list changed"),
        ("doubled", "member list changed"),
        ("emptied", "member length changed"),
        ("edited", "member content changed"),
    ],
)
def test_a_changed_archive_is_refused(tmp_path: Path, change: str, reason: str) -> None:
    """Refuse an archive whose member list, a member's length or its content changed.

    Parameters
    ----------
    tmp_path : Path
        The case's private directory.
    change : str
        The change made to the closed archive.
    reason : str
        The refusal the verification states.
    """
    archive, inventory = _packed(tmp_path)
    _rewrite(archive, change)
    with pytest.raises(ValueError, match=reason):
        verify_dataset_archive(archive, inventory, _checkpoint(tmp_path))
