# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Linux check that a stored comment survives a power loss

"""A comment is on the disk when Studio reports it, or the file is as it was before.

The kernel refuses or reports the synchronisations of a real process under ``strace``.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from sc_neurocore.studio.workspace_review import REVIEW_FILE, add_comment, list_comments
from sc_neurocore.studio.workspace_store import WorkspaceStore
from tools.host_limits import time_limit

COMMENT = """
import json, sys
from pathlib import Path
from sc_neurocore.studio.workspace_review import add_comment
from sc_neurocore.studio.workspace_store import WorkspaceStore

try:
    add_comment(WorkspaceStore(root=Path(sys.argv[1])), "study", 1, author="ada", body="New.")
except OSError as error:
    print(json.dumps(error.strerror))
else:
    print(json.dumps(None))
"""


def _comment(store: WorkspaceStore, trace: Path, *faults: str) -> tuple[str | None, list[str]]:
    """Comment from a traced process; return its error and the synchronised paths."""
    tracer = shutil.which("strace")
    assert tracer is not None, "the Linux workspace durability check requires strace"
    ended = subprocess.run(
        [tracer, "-qq", "-yy", "-e", "trace=fsync", *faults, "-o", str(trace)]
        + [sys.executable, "-c", COMMENT, str(store.root)],
        capture_output=True,
        text=True,
        timeout=time_limit(60),
    )
    assert ended.returncode == 0, ended.stderr
    error: str | None = json.loads(ended.stdout)
    lines = trace.read_text(encoding="utf-8").splitlines()
    return error, [line.partition("<")[2].partition(">")[0] for line in lines if "fsync(" in line]


@pytest.fixture
def store(tmp_path: Path) -> WorkspaceStore:
    """Hold one project with one revision and no comment."""
    projects = WorkspaceStore(root=tmp_path.resolve() / "projects")
    projects.save("study", {"gain": 1}, expected_revision=None)
    return projects


def test_the_comment_and_the_name_of_a_new_file_are_synchronised(
    store: WorkspaceStore, tmp_path: Path
) -> None:
    """Synchronise the file each time, and its directory when the file is new."""
    directory = store.workspace_dir("study")
    review = directory / REVIEW_FILE

    assert _comment(store, tmp_path / "first") == (None, [str(review), str(directory)])
    assert _comment(store, tmp_path / "second") == (None, [str(review)])
    assert len(list_comments(store, "study")["comments"]) == 2


@pytest.mark.parametrize(("refused", "earlier"), [(1, False), (2, False), (1, True)])
def test_a_comment_that_is_not_on_the_disk_is_taken_back(
    store: WorkspaceStore, tmp_path: Path, refused: int, earlier: bool
) -> None:
    """Report the error and leave no comment, whichever synchronisation the disk refuses."""
    if earlier:
        add_comment(store, "study", 1, author="ada", body="Earlier.")
    path = store.workspace_dir("study") / REVIEW_FILE
    stored = path.read_bytes() if earlier else b""

    error, _ = _comment(store, tmp_path / "trace", "-e", f"inject=fsync:error=EIO:when={refused}")

    assert error == "Input/output error"
    assert path.read_bytes() == stored
    add_comment(store, "study", 1, author="ada", body="Again.")
    assert list_comments(store, "study")["comments"][-1]["body"] == "Again."
