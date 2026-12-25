# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the history of a project that is not stored

"""The history tells a project that is not stored from one whose revisions cannot be read.

An administrator and the local user got an empty history for every name that holds nothing,
while each other request about such a name was answered with HTTP 404.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest
from starlette.testclient import TestClient

from sc_neurocore.studio.project import project_revisions
from tests.test_studio_workspace_listing import client as client
from tests.test_studio_workspace_listing import root as root


def _nothing(root: Path) -> None:
    """Leave the project root as it is."""


def _empty_directory(root: Path) -> None:
    """Leave the directory that a first save made before it wrote its revision."""
    (root / "study" / "revisions").mkdir(parents=True)


def _unreadable_old_file(root: Path) -> None:
    """Leave a file from before revisions that holds no document."""
    (root / "study.json").write_bytes(b"{")


@pytest.mark.parametrize("leave", [_nothing, _empty_directory, _unreadable_old_file])
def test_a_name_that_holds_no_project_has_no_history(
    client: TestClient, root: Path, leave: Callable[[Path], None]
) -> None:
    """Answer as every other request about the name does, and do not list it."""
    root.mkdir(exist_ok=True)
    leave(root)

    answers = [
        client.get(f"/api/project/{path}")
        for path in ("study/revisions", "load/study", "study/comments", "study/export")
    ]

    assert [(answer.status_code, answer.json()) for answer in answers] == [
        (404, {"detail": "Project 'study' not found"})
    ] * 4
    assert client.get("/api/project/list").json() == []
    with pytest.raises(KeyError, match="study"):
        project_revisions("study")


@pytest.mark.parametrize("lost", ["head.json", "revisions/1.json"])
def test_a_stored_project_without_a_readable_revision_has_an_empty_history(
    client: TestClient, root: Path, lost: str
) -> None:
    """Keep a damaged project apart from an absent one, whichever of its files is gone."""
    saved = client.post(
        "/api/project/save",
        json={"name": "study", "state": {"note": "kept"}, "expected_revision": None},
    )
    assert saved.status_code == 200, saved.text
    (root / "study" / "revisions" / "1.json").write_bytes(b"{")
    (root / "study" / lost).unlink()

    history = client.get("/api/project/study/revisions")

    assert (history.status_code, history.json()) == (200, {"name": "study", "revisions": []})


def test_a_readable_revision_is_shown_whatever_else_is_lost(client: TestClient, root: Path) -> None:
    """Show the second revision when the first one cannot be opened and the head is gone."""
    for expected in (None, 1):
        saved = client.post(
            "/api/project/save",
            json={"name": "study", "state": {"note": "kept"}, "expected_revision": expected},
        )
        assert saved.status_code == 200, saved.text
    (root / "study" / "head.json").unlink()
    (root / "study" / "revisions" / "1.json").unlink()
    (root / "study" / "revisions" / "1.json").mkdir()

    history = client.get("/api/project/study/revisions").json()

    assert [entry["revision"] for entry in history["revisions"]] == [2]


def test_a_deleted_project_has_no_history_until_it_is_restored(client: TestClient) -> None:
    """Answer HTTP 404 while the project is in the trash and its history afterwards."""
    saved = client.post(
        "/api/project/save",
        json={"name": "study", "state": {"note": "kept"}, "expected_revision": None},
    )
    assert saved.status_code == 200, saved.text
    stored = client.get("/api/project/study/revisions").json()
    assert [entry["revision"] for entry in stored["revisions"]] == [1]
    token = client.delete("/api/project/study").json()["token"]

    assert client.get("/api/project/study/revisions").status_code == 404

    assert client.post("/api/project/restore", json={"token": token}).status_code == 200
    assert client.get("/api/project/study/revisions").json() == stored
