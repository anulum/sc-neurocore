# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — verified recording archive budgets

"""Exercise real ZIP output and its independent decoded and download limits."""

import os
from pathlib import Path
from random import Random
from zipfile import ZipFile

import pytest

from sc_neurocore.studio.platform.recording_archive import archive_recording


def test_recording_archive_preserves_the_selected_package(tmp_path: Path) -> None:
    """Write the selected native and evidence bytes under their relative names."""
    native = tmp_path / "native"
    conversion = tmp_path / "conversion"
    native.mkdir()
    conversion.mkdir()
    (native / "empty").mkdir()
    payload = {
        "native/recording.slog": b"exact native sample",
        "conversion/report.json": b'{"digest":"selected"}',
    }
    for name, data in payload.items():
        (tmp_path / name).write_bytes(data)
    (tmp_path / "unselected").write_bytes(b"outside the approved package")
    archive = tmp_path / "recording.zip"
    marks: list[int] = []

    def checkpoint() -> None:
        """Observe when the writer advances across members and chunks."""
        marks.append(len(marks))

    archive_recording(
        tmp_path, archive, 4096, checkpoint, roots=("native", "conversion"), compressed=True
    )
    with ZipFile(archive) as observed:
        assert set(observed.namelist()) == set(payload)
        assert {name: observed.read(name) for name in observed.namelist()} == payload
    assert marks


@pytest.mark.parametrize(
    ("payload", "maximum", "compressed", "input_maximum", "message"),
    [
        pytest.param(b"x" * 96, 4096, True, 64, "uncompressed byte budget", id="decoded"),
        pytest.param(b"x" * 60, 64, False, 4096, "download budget", id="stored-data"),
        pytest.param(b"x", 64, False, 4096, "download budget", id="directory-overhead"),
        pytest.param(
            Random(71).randbytes(2 << 16),
            256,
            True,
            2 << 16,
            "download budget",
            id="deflated-data",
        ),
    ],
)
def test_recording_archive_refuses_each_byte_ceiling(
    tmp_path: Path,
    payload: bytes,
    maximum: int,
    compressed: bool,
    input_maximum: int,
    message: str,
) -> None:
    """A large decoded package or completed ZIP fails its corresponding limit."""
    (tmp_path / "recording").write_bytes(payload)
    with pytest.raises(ValueError, match=message):
        archive_recording(
            tmp_path,
            tmp_path / "out.zip",
            maximum,
            lambda: None,
            roots=("recording",),
            compressed=compressed,
            max_uncompressed_bytes=input_maximum,
        )


def test_recording_archive_requires_each_selected_root(tmp_path: Path) -> None:
    """A missing selected member fails before an archive can be published."""
    with pytest.raises(ValueError, match="not an ordinary file"):
        archive_recording(tmp_path, tmp_path / "out.zip", 4096, lambda: None, roots=("missing",))


@pytest.mark.parametrize("linked", ["root", "member"])
def test_recording_archive_refuses_links(tmp_path: Path, linked: str) -> None:
    """A linked selected root or a linked member is refused rather than followed."""
    outside = tmp_path / "outside"
    outside.write_bytes(b"not part of the package")
    work = tmp_path / "work"
    work.mkdir()
    if linked == "root":
        (work / "native").symlink_to(outside)
    else:
        (work / "native").mkdir()
        (work / "native" / "recording.slog").symlink_to(outside)
    with pytest.raises(ValueError, match="unexpected link"):
        archive_recording(work, tmp_path / "out.zip", 4096, lambda: None, roots=("native",))


def test_a_member_replaced_by_a_link_after_the_check_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The member is opened without following a link, so a late replacement cannot be read."""
    outside = tmp_path / "outside"
    outside.write_bytes(b"not part of the package")
    work = tmp_path / "work"
    (work / "native").mkdir(parents=True)
    member = work / "native" / "recording.slog"
    member.symlink_to(outside)
    real_is_symlink = Path.is_symlink
    real_is_file = Path.is_file

    def checked_before_replacement(path: Path) -> bool:
        """Report the member as the ordinary file it was when it was checked."""
        return False if path == member else real_is_symlink(path)

    def ordinary_before_replacement(path: Path) -> bool:
        """Report the member as an ordinary file at check time."""
        return True if path == member else real_is_file(path)

    monkeypatch.setattr(Path, "is_symlink", checked_before_replacement)
    monkeypatch.setattr(Path, "is_file", ordinary_before_replacement)
    with pytest.raises(OSError):
        archive_recording(work, tmp_path / "out.zip", 4096, lambda: None, roots=("native",))


def test_a_member_replaced_by_a_fifo_after_the_check_is_refused_without_waiting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A FIFO swapped in after the check is opened without blocking and refused."""
    work = tmp_path / "work"
    (work / "native").mkdir(parents=True)
    member = work / "native" / "recording.slog"
    os.mkfifo(member)
    real_is_file = Path.is_file

    def ordinary_before_replacement(path: Path) -> bool:
        """Report the member as the ordinary file it was when it was checked."""
        return True if path == member else real_is_file(path)

    monkeypatch.setattr(Path, "is_file", ordinary_before_replacement)
    with pytest.raises(ValueError, match="not an ordinary file"):
        archive_recording(work, tmp_path / "out.zip", 4096, lambda: None, roots=("native",))
