# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the file that holds the review comments

"""Append to a stored review history only when each line is one comment of a sound thread."""

from __future__ import annotations

import errno
import json
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from sc_neurocore.studio.workspace_review import (
    REVIEW_FILE,
    WorkspaceReviewStorageError,
    add_comment,
    list_comments,
)
from sc_neurocore.studio.workspace_store import WorkspaceStore
from tools.host_limits import time_limit

Record = dict[str, Any]


@pytest.fixture
def store(tmp_path: Path) -> WorkspaceStore:
    """Hold one project with two revisions, a comment on the first and a reply to it."""
    projects = WorkspaceStore(root=tmp_path / "projects")
    projects.save("study", {"gain": 1}, expected_revision=None)
    projects.save("study", {"gain": 2}, expected_revision=1)
    first = add_comment(projects, "study", 1, author="ada", body="Why this gain?")
    add_comment(projects, "study", 1, author="ben", body="Measured.", reply_to=first.comment_id)
    return projects


def _file(store: WorkspaceStore) -> Path:
    """Return the file with the comments of the project."""
    return store.workspace_dir("study") / REVIEW_FILE


def _bodies(store: WorkspaceStore) -> list[str]:
    """Return the text of every comment that the project shows."""
    return [comment["body"] for comment in list_comments(store, "study")["comments"]]


@pytest.mark.parametrize(
    ("ending", "joint"),
    [(b"\n", b""), (b"\r\n", b""), (b"", b"\n"), (b"\r", b"\n"), (b"\n\n", b"")],
    ids=["lf", "crlf", "no-ending", "cr", "blank-line"],
)
def test_a_new_comment_starts_on_a_line_of_its_own(
    store: WorkspaceStore, ending: bytes, joint: bytes
) -> None:
    """Keep every stored byte and complete only a missing line feed."""
    path = _file(store)
    stored = path.read_bytes().removesuffix(b"\n") + ending
    path.write_bytes(stored)

    added = add_comment(store, "study", 2, author="ada", body="Then keep it.")

    after = path.read_bytes()
    assert after.startswith(stored + joint)
    line = after.removeprefix(stored + joint)
    assert line.endswith(b"\n") and line.count(b"\n") == 1
    assert json.loads(line)["comment_id"] == added.comment_id
    assert _bodies(store) == ["Why this gain?", "Measured.", "Then keep it."]


def _repeat_id(first: Record, reply: Record) -> list[Record]:
    """Give both comments the same id."""
    return [first, {**reply, "comment_id": first["comment_id"], "reply_to": None}]


def _answer_itself(first: Record, reply: Record) -> list[Record]:
    """Let the second comment answer itself."""
    return [first, {**reply, "reply_to": reply["comment_id"]}]


def _answer_nothing(first: Record, reply: Record) -> list[Record]:
    """Let the second comment answer a comment that is not stored."""
    return [first, {**reply, "reply_to": "0" * 16}]


def _answer_other_revision(first: Record, reply: Record) -> list[Record]:
    """Let the second comment answer a comment on another revision."""
    return [{**first, "revision": 2}, reply]


def _answer_later(first: Record, reply: Record) -> list[Record]:
    """Store the answer before the comment that it answers."""
    return [reply, first]


@pytest.mark.parametrize(
    ("damage", "place"),
    [
        (_repeat_id, "line 2 of review.jsonl repeats the id of an earlier comment"),
        (_answer_itself, "line 2 of review.jsonl answers no earlier comment on its revision"),
        (_answer_nothing, "line 2 of review.jsonl answers no earlier comment on its revision"),
        (
            _answer_other_revision,
            "line 2 of review.jsonl answers no earlier comment on its revision",
        ),
        (_answer_later, "line 1 of review.jsonl answers no earlier comment on its revision"),
    ],
)
def test_a_broken_thread_is_neither_shown_nor_continued(
    store: WorkspaceStore, damage: Callable[[Record, Record], list[Record]], place: str
) -> None:
    """Refuse the whole history with the damaged line, and leave its bytes alone."""
    path = _file(store)
    first, reply = map(json.loads, path.read_text(encoding="utf-8").splitlines())
    path.write_text(
        "".join(json.dumps(record) + "\n" for record in damage(first, reply)), encoding="utf-8"
    )
    stored = path.read_bytes()

    with pytest.raises(WorkspaceReviewStorageError) as shown:
        list_comments(store, "study")
    with pytest.raises(WorkspaceReviewStorageError) as added:
        add_comment(store, "study", 2, author="ada", body="On another revision.")

    assert str(shown.value) == str(added.value) == place
    assert path.read_bytes() == stored


#: Add a comment of 16 000 bytes while no file may grow beyond 12 288. The files that lock the
#: project stay below that, so the system stops the comment and nothing else.
FULL_DISK = """
import resource, sys
from pathlib import Path
from sc_neurocore.studio.workspace_review import MAX_COMMENT_CHARS, add_comment
from sc_neurocore.studio.workspace_store import WorkspaceStore

store = WorkspaceStore(root=Path(sys.argv[1]))
resource.setrlimit(resource.RLIMIT_FSIZE, (12_288, resource.RLIM_INFINITY))
try:
    add_comment(store, "study", 2, author="ada", body="\U0001d11e" * MAX_COMMENT_CHARS)
except OSError as error:
    print(error.errno)
finally:
    resource.setrlimit(resource.RLIMIT_FSIZE, (resource.RLIM_INFINITY, resource.RLIM_INFINITY))
"""


@pytest.mark.parametrize("first", [False, True], ids=["later-comment", "first-comment"])
def test_a_comment_that_does_not_fit_on_the_disk_leaves_no_half(
    store: WorkspaceStore, first: bool
) -> None:
    """Return to the former bytes when the system stops the write in the middle."""
    path = _file(store)
    if first:
        path.unlink()
    stored = b"" if first else path.read_bytes()

    ended = subprocess.run(
        [sys.executable, "-c", FULL_DISK, str(path.parents[1])],
        capture_output=True,
        text=True,
        timeout=time_limit(120),
    )

    assert ended.returncode == 0, ended.stderr
    assert ended.stdout.strip() == str(errno.EFBIG)
    assert path.read_bytes() == stored
    add_comment(store, "study", 2, author="ada", body="There is room again.")
    assert _bodies(store)[-1] == "There is room again."
