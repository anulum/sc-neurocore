# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Contracts of the copy made before projects had owners

"""Hold the copy of earlier projects to their bytes, to one run and to its refusals."""

from __future__ import annotations

import hashlib
import shutil
import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import pytest

from sc_neurocore.studio.workspace_lock import workspace_lock
from sc_neurocore.studio.workspace_store import WorkspaceStore
from sc_neurocore.studio.workspace_upgrade import (
    CHECKSUM_FILE,
    COPIED_PROJECTS_DIR,
    COPY_DIR,
    ProjectCopyRefused,
    keep_projects_before_owners,
)
from tests.studio_projects_4_2_0 import lay_out
from tools.host_limits import time_limit


@pytest.fixture
def root(tmp_path: Path) -> Iterator[Path]:
    """Give the projects of a server 4.2.0 and make them writable again at the end."""
    folder = tmp_path / "projects"
    lay_out(folder)
    yield folder
    folder.chmod(0o700)


def _copied(root: Path) -> dict[str, str]:
    """Return the text of each copied project file by its place."""
    projects = root / COPY_DIR / COPIED_PROJECTS_DIR
    return {
        path.relative_to(projects).as_posix(): path.read_text(encoding="utf-8")
        for path in projects.rglob("*")
        if path.is_file()
    }


def test_the_copy_holds_each_earlier_project_and_its_digests(root: Path) -> None:
    """The projects and the trash are copied byte for byte into a private folder."""
    stored = lay_out(root)
    # The old version had made the project ``flat`` of this file already.
    del stored["flat.json"]

    kept = keep_projects_before_owners(root)

    assert kept == root / COPY_DIR
    assert _copied(root) == stored
    assert kept.stat().st_mode & 0o077 == 0
    lines = (kept / CHECKSUM_FILE).read_text(encoding="utf-8").splitlines()
    assert sorted(lines) == sorted(
        f"{hashlib.sha256(text.encode()).hexdigest()}  {COPIED_PROJECTS_DIR}/{place}"
        for place, text in stored.items()
    )


def test_the_copy_is_made_once(root: Path) -> None:
    """Work that comes later does not get into it."""
    keep_projects_before_owners(root)
    first = _copied(root)
    WorkspaceStore(root=root).save("bobwork", {"note": "later"}, expected_revision=1)

    assert keep_projects_before_owners(root) == root / COPY_DIR
    assert _copied(root) == first


def test_a_project_of_an_account_is_never_copied(root: Path) -> None:
    """The earlier version would show the copy to every account."""
    store = WorkspaceStore(root=root)
    store.save("private", {"note": "of alice"}, owner="alice", actor="alice", is_admin=False)
    store.save("private-too", {}, owner="alice", actor="alice", is_admin=False)
    store.delete("private-too")

    keep_projects_before_owners(root)

    assert not [place for place in _copied(root) if "private" in place]


def test_a_project_whose_owner_cannot_be_read_is_not_copied(root: Path) -> None:
    """Its head may have named an account."""
    (root / "bobwork" / "head.json").write_text("{", encoding="utf-8")

    keep_projects_before_owners(root)

    copied = _copied(root)
    assert "study/head.json" in copied
    assert not [place for place in copied if place.startswith("bobwork")]


def test_a_file_of_the_first_version_is_copied_as_it_is(tmp_path: Path) -> None:
    """One that is no project, a link and a link inside a project are left out."""
    root = tmp_path / "projects"
    stored = lay_out(root)
    shutil.rmtree(root / "flat")
    (root / "notes.json").write_text("[]", encoding="utf-8")
    (root / "notes.txt").write_text("mine", encoding="utf-8")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "head.json").write_text(stored["study/head.json"], encoding="utf-8")
    (root / "linked").symlink_to(outside)
    (root / "study" / "linked.json").symlink_to(outside / "head.json")

    keep_projects_before_owners(root)

    copied = _copied(root)
    assert copied["flat.json"] == stored["flat.json"]
    assert not [place for place in copied if "linked" in place or "notes" in place]


def test_a_folder_without_earlier_projects_gets_no_copy(tmp_path: Path) -> None:
    """A new server and one whose projects all have owners change nothing."""
    assert keep_projects_before_owners(tmp_path / "absent") is None
    assert not (tmp_path / "absent").exists()
    root = tmp_path / "projects"
    WorkspaceStore(root=root).save("private", {}, owner="alice")

    assert keep_projects_before_owners(root) is None
    assert not (root / COPY_DIR).exists()


def test_an_interrupted_copy_is_made_again(root: Path) -> None:
    """What an earlier start left behind is no copy yet."""
    partial = root / f"{COPY_DIR}.partial"
    partial.mkdir()
    (partial / "half").write_text("a", encoding="utf-8")

    assert keep_projects_before_owners(root) == root / COPY_DIR
    assert not partial.exists()
    assert "study/revisions/2.json" in _copied(root)


def test_two_servers_make_one_copy(root: Path) -> None:
    """The one that waited finds the copy of the other."""
    found: list[Path | None] = []
    with workspace_lock(root, "before-project-owners"):
        second = threading.Thread(target=lambda: found.append(keep_projects_before_owners(root)))
        second.start()
        deadline = time.monotonic() + time_limit(120)
        while time.monotonic() < deadline and not _waits_for_the_lock(second):
            time.sleep(0.01)
        first = keep_projects_before_owners(root)
    second.join(time_limit(120))

    assert found == [first] == [root / COPY_DIR]


def _waits_for_the_lock(thread: threading.Thread) -> bool:
    """Tell whether a thread stands in the lock of a workspace."""
    frame = sys._current_frames().get(thread.ident or 0)
    while frame is not None:
        if frame.f_code.co_name == "workspace_lock":
            return True
        frame = frame.f_back
    return False


def test_a_copy_that_fails_refuses_the_start_and_can_be_repeated(root: Path) -> None:
    """A file that cannot be read ends the copy, and the projects stay as they are."""
    unreadable = root / "study" / "revisions" / "1.json"
    unreadable.chmod(0)
    with pytest.raises(ProjectCopyRefused, match=r"\(Permission denied\), so Studio did not start"):
        keep_projects_before_owners(root)
    assert not (root / COPY_DIR).exists()
    assert not (root / f"{COPY_DIR}.partial").exists()
    unreadable.chmod(0o600)

    assert keep_projects_before_owners(root) == root / COPY_DIR


def test_a_folder_that_cannot_be_written_refuses_the_start(root: Path) -> None:
    """The reason names no path."""
    root.chmod(0o500)
    with pytest.raises(ProjectCopyRefused, match="so Studio did not start") as refused:
        keep_projects_before_owners(root)
    assert str(root) not in str(refused.value)
