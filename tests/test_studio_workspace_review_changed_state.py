# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests that a review thread is about one state

"""A review thread is about one state, also when the file of a revision was changed by hand."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import httpx2
import pytest
from starlette.testclient import TestClient

from sc_neurocore.studio.workspace_review import REVIEW_FILE
from sc_neurocore.studio.workspace_store import state_digest
from tests.test_studio_workspace_listing import client as client
from tests.test_studio_workspace_listing import root as root

READ = {"dt": 0.1}
CHANGED = {"dt": 0.2}
REFUSED = {
    "error": "workspace_review_state_changed",
    "reason": (
        "revision 1 no longer holds the state that this comment is about; open it again and "
        "write a new comment. Nothing was added."
    ),
}


def _comment(client: TestClient, body: str, **stated: str) -> httpx2.Response:
    """Send a comment on revision 1 of the project."""
    return client.post("/api/project/study/revisions/1/comments", json={"body": body, **stated})


@pytest.fixture
def first(client: TestClient, root: Path) -> dict[str, Any]:
    """Comment on a revision, then change the state in its file."""
    saved = client.post("/api/project/save", json={"name": "study", "state": READ})
    assert saved.status_code == 200, saved.text
    comment: dict[str, Any] = _comment(client, "Why this step?").json()
    assert comment["state_sha256"] == state_digest(READ)
    path = root / "study" / "revisions" / "1.json"
    text = path.read_text(encoding="utf-8")
    assert text.count('"dt": 0.1') == 1
    path.write_text(text.replace('"dt": 0.1', '"dt": 0.2'), encoding="utf-8")
    return comment


@pytest.mark.parametrize("stated", [{}, {"state_sha256": state_digest(CHANGED)}])
def test_a_reply_does_not_carry_a_thread_to_another_state(
    client: TestClient, root: Path, first: dict[str, Any], stated: dict[str, str]
) -> None:
    """Refuse the reply, add nothing, and still show the comment as one on a former state."""
    stored = (root / "study" / REVIEW_FILE).read_bytes()

    refused = _comment(client, "Because of the spike.", reply_to=first["comment_id"], **stated)

    assert (refused.status_code, refused.json()) == (409, {"detail": REFUSED})
    assert (root / "study" / REVIEW_FILE).read_bytes() == stored
    (listed,) = client.get("/api/project/study/comments").json()["comments"]
    assert listed == {**first, "revision_status": "changed"}


def test_a_new_thread_begins_on_the_state_that_is_there(
    client: TestClient, first: dict[str, Any]
) -> None:
    """Accept a comment on the present state and a reply to it."""
    comment = _comment(client, "The step is 0.2 now.")
    assert comment.status_code == 200, comment.text
    reply = _comment(client, "Agreed.", reply_to=comment.json()["comment_id"])
    assert reply.status_code == 200, reply.text

    listed = client.get("/api/project/study/comments").json()["comments"]
    assert [entry["revision_status"] for entry in listed] == ["changed", "matches", "matches"]
    assert {entry["state_sha256"] for entry in listed[1:]} == {state_digest(CHANGED)}


def test_a_comment_that_states_what_was_read_is_compared(
    client: TestClient, first: dict[str, Any]
) -> None:
    """Refuse the digest of the former state and accept the one of an opened revision."""
    refused = _comment(client, "Why this step?", state_sha256=first["state_sha256"])
    assert (refused.status_code, refused.json()) == (409, {"detail": REFUSED})

    opened = client.get("/api/project/load/study").json()
    (revision,) = client.get("/api/project/study/revisions").json()["revisions"]
    assert opened["state_sha256"] == revision["state_sha256"] == state_digest(CHANGED)
    accepted = _comment(client, "Why this step?", state_sha256=opened["state_sha256"])
    assert accepted.status_code == 200, accepted.text


def test_a_view_of_former_content_adds_no_comment(client: TestClient, root: Path) -> None:
    """Only a note differs; name, number and project stay, and so do the comments."""
    saves: list[dict[str, Any]] = [
        {"name": "study", "state": {"note": "first"}},
        {"name": "study", "state": {"note": "read"}, "expected_revision": 1},
    ]
    for document in saves:
        saved = client.post("/api/project/save", json=document)
        assert saved.status_code == 200, saved.text
    opened = client.get("/api/project/load/study").json()
    assert opened["state_sha256"] == saved.json()["state_sha256"]
    path = root / "study" / "revisions" / "2.json"
    path.write_text(path.read_text(encoding="utf-8").replace('"read"', '"other"'), encoding="utf-8")
    now = client.get("/api/project/load/study").json()
    assert (now["name"], now["revision"], now["project_id"]) == ("study", 2, opened["project_id"])

    def comment(view: dict[str, Any]) -> httpx2.Response:
        """Send a comment from a view that opened this content."""
        stated = {name: view[name] for name in ("project_id", "state_sha256")}
        return client.post(
            "/api/project/study/revisions/2/comments", json={"body": "Agreed.", **stated}
        )

    refused = {**REFUSED, "reason": REFUSED["reason"].replace("revision 1", "revision 2")}
    first = comment(opened)
    assert (first.status_code, first.json()) == (409, {"detail": refused})
    assert not (root / "study" / REVIEW_FILE).exists()
    assert comment(now).status_code == 200
    stored = (root / "study" / REVIEW_FILE).read_bytes()
    later = comment(opened)
    assert (later.status_code, later.json()) == (409, {"detail": refused})
    assert (root / "study" / REVIEW_FILE).read_bytes() == stored
