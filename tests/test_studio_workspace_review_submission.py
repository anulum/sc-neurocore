# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — A comment that is sent again

"""A comment whose answer was lost can be sent again and is stored once."""

from __future__ import annotations

import json
import socket
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import httpx2
import pytest
import uvicorn
from starlette.testclient import TestClient

from sc_neurocore.studio.workspace_review import (
    REVIEW_FILE,
    WorkspaceReviewRefused,
    add_comment,
    list_comments,
)
from sc_neurocore.studio.workspace_store import WorkspaceStore, state_digest
from tests.test_studio_workspace_listing import client as client
from tests.test_studio_workspace_listing import root as root
from tools.host_limits import time_limit

KEY = "4c1f3f0e-6f0a-4e0c-9d4b-0d5a2f9a7b11"
OTHER_KEY = "a" * 16
COMMENTS = "/api/project/study/revisions/{}/comments"
MALFORMED = "a submission key has 16 to 64 letters, digits and hyphens, such as a UUID"
TAKEN = (
    "this submission key belongs to another comment of yours, which is stored; send a new comment "
    "with a new key"
)


@pytest.fixture
def study(client: TestClient, root: Path) -> Path:
    """Save a project with two revisions and return the place of its comments."""
    for number, step in enumerate((0.1, 0.2)):
        document: dict[str, Any] = {"name": "study", "state": {"dt": step}}
        if number:
            document["expected_revision"] = number
        assert client.post("/api/project/save", json=document).status_code == 200
    return root / "study" / REVIEW_FILE


def _send(client: TestClient, body: str, revision: int = 1, **stated: str) -> httpx2.Response:
    """Send a comment as the page does."""
    return client.post(COMMENTS.format(revision), json={"body": body, **stated})


def test_the_same_submission_answers_with_the_stored_comment(
    client: TestClient, study: Path
) -> None:
    """The second request adds nothing and cannot be told from the first by its answer."""
    first = _send(client, "Why this step?", submission_key=KEY)
    stored = study.read_bytes()
    again = _send(client, "  Why this step?\n", submission_key=KEY)
    assert (first.status_code, again.status_code) == (200, 200), again.text
    assert again.json() == first.json()
    assert study.read_bytes() == stored
    assert json.loads(stored)["submission_key"] == KEY
    (listed,) = client.get("/api/project/study/comments").json()["comments"]
    assert listed == {**first.json(), "revision_status": "matches"}
    assert "submission_key" not in listed


def test_an_equal_comment_sent_on_purpose_is_stored(client: TestClient, study: Path) -> None:
    """A new key, or no key, says that the author means a second comment."""
    keys: list[dict[str, str]] = [
        {"submission_key": KEY},
        {"submission_key": OTHER_KEY},
        {},
        {},
    ]
    answers = [_send(client, "Same words.", 1, **stated).json() for stated in keys]
    assert len({answer["comment_id"] for answer in answers}) == 4
    assert len(study.read_text(encoding="utf-8").splitlines()) == 4


def test_a_key_does_not_stand_for_another_comment(client: TestClient, study: Path) -> None:
    """Other text, another revision, another parent or another state is refused; nothing is added."""
    thread = _send(client, "First.").json()["comment_id"]
    accepted = _send(client, "Second.", submission_key=KEY, state_sha256=state_digest({"dt": 0.1}))
    assert accepted.status_code == 200, accepted.text
    stored = study.read_bytes()
    for refused in (
        _send(client, "Third.", submission_key=KEY),
        _send(client, "Second.", revision=2, submission_key=KEY),
        _send(client, "Second.", submission_key=KEY, reply_to=thread),
        _send(client, "Second.", submission_key=KEY, state_sha256=state_digest({"dt": 0.2})),
    ):
        assert (refused.status_code, refused.json()) == (422, {"detail": TAKEN})
    assert study.read_bytes() == stored
    assert _send(client, "Second.", submission_key=KEY).json() == accepted.json()


def test_a_stored_comment_is_found_after_its_revision_was_removed(
    client: TestClient, study: Path
) -> None:
    """The answer says that the comment is stored; a new comment on that revision is refused."""
    first = _send(client, "Why this step?", submission_key=KEY)
    stored = study.read_bytes()
    (study.parent / "revisions" / "1.json").unlink()
    again = _send(client, "Why this step?", submission_key=KEY)
    assert (again.status_code, again.json()) == (200, first.json())
    late = _send(client, "And this one?", submission_key=OTHER_KEY)
    assert (late.status_code, late.json()) == (404, {"detail": "Project 'study' has no revision 1"})
    assert study.read_bytes() == stored


def test_a_key_belongs_to_one_account(client: TestClient, study: Path, root: Path) -> None:
    """Two accounts that chose the same key store two comments, each found by its own author."""
    store = WorkspaceStore(root=root)
    first, second = (
        add_comment(store, "study", 1, author=author, body="Read.", submission_key=KEY)
        for author in ("ada", "ben")
    )
    assert first.comment_id != second.comment_id
    again = add_comment(store, "study", 1, author="ben", body="Read.", submission_key=KEY)
    assert again == second
    assert [entry["author"] for entry in list_comments(store, "study")["comments"]] == [
        "ada",
        "ben",
    ]


@pytest.mark.parametrize(
    "key", ["", "a" * 15, "a" * 65, "é" * 16, "a" * 16 + "\n", "a b" * 8, "a_b" * 8]
)
def test_a_malformed_key_is_refused(client: TestClient, study: Path, key: str) -> None:
    """The reason says what a key looks like, and nothing is written."""
    refused = _send(client, "Hello.", submission_key=key)
    assert (refused.status_code, refused.json()) == (422, {"detail": MALFORMED})
    assert not study.exists()


@pytest.mark.parametrize("key", ["a" * 16, "Z-9" * 21 + "z"])
def test_the_shortest_and_the_longest_key_are_kept(
    client: TestClient, study: Path, key: str
) -> None:
    """Both ends of the stated range work, also when the file is read again."""
    first = _send(client, "Hello.", submission_key=key)
    assert first.status_code == 200, first.text
    assert _send(client, "Hello.", submission_key=key).json() == first.json()


@pytest.mark.parametrize("key", [7, "short", ["a" * 16]])
def test_a_stored_key_that_no_submission_has_is_damage(
    client: TestClient, study: Path, key: object
) -> None:
    """A retry must not be judged by a line that nobody can have written."""
    assert _send(client, "Hello.", submission_key=KEY).status_code == 200
    record = {**json.loads(study.read_text(encoding="utf-8")), "submission_key": key}
    study.write_text(json.dumps(record) + "\n", encoding="utf-8")
    refused = client.get("/api/project/study/comments")
    assert refused.status_code == 500
    assert "line 1 of review.jsonl holds no complete comment" in refused.json()["detail"]["reason"]


def test_a_comment_of_a_former_release_stays_readable(client: TestClient, study: Path) -> None:
    """A line without a key is written and read as before, and its comment can be answered."""
    first = _send(client, "Hello.").json()
    assert json.loads(study.read_text(encoding="utf-8")) == first
    reply = _send(client, "Yes.", reply_to=first["comment_id"], submission_key=KEY)
    assert reply.status_code == 200, reply.text
    listed = client.get("/api/project/study/comments").json()["comments"]
    assert [entry["body"] for entry in listed] == ["Hello.", "Yes."]


def test_a_retry_finds_its_comment_after_the_revision_was_changed(
    client: TestClient, study: Path
) -> None:
    """The comment was stored about the state that its author read; that stays its answer."""
    read = state_digest({"dt": 0.1})
    first = _send(client, "Hello.", submission_key=KEY, state_sha256=read)
    path = study.parent / "revisions" / "1.json"
    text = path.read_text(encoding="utf-8")
    path.write_text(text.replace('"dt": 0.1', '"dt": 0.3'), encoding="utf-8")
    again = _send(client, "Hello.", submission_key=KEY, state_sha256=read)
    assert (again.status_code, again.json()) == (200, first.json())
    fresh = _send(client, "Hello.", submission_key=OTHER_KEY, state_sha256=read)
    assert fresh.json()["detail"]["error"] == "workspace_review_state_changed"


def test_submissions_that_arrive_together_are_stored_once(root: Path) -> None:
    """The key is looked up under the same lock that the line is written under."""
    store = WorkspaceStore(root=root)
    store.save("study", {"dt": 0.1})
    start = threading.Barrier(8)

    def submit(_: int) -> str:
        start.wait(timeout=time_limit(60))
        return add_comment(
            WorkspaceStore(root=root), "study", 1, author="ada", body="Now.", submission_key=KEY
        ).comment_id

    with ThreadPoolExecutor(8) as pool:
        ids = set(pool.map(submit, range(8)))
    (listed,) = list_comments(store, "study")["comments"]
    assert ids == {listed["comment_id"]}


def test_the_library_refuses_with_the_same_reason(root: Path) -> None:
    """A caller without the service gets the authored refusal."""
    store = WorkspaceStore(root=root)
    store.save("study", {"dt": 0.1})
    add_comment(store, "study", 1, author="ada", body="One.", submission_key=KEY)
    with pytest.raises(WorkspaceReviewRefused) as refused:
        add_comment(store, "study", 1, author="ada", body="Two.", submission_key=KEY)
    assert str(refused.value) == TAKEN


def test_a_comment_whose_answer_was_lost_is_sent_again(client: TestClient, study: Path) -> None:
    """A real connection ends after the comment was stored and before its answer was read."""
    body = json.dumps({"body": "Did this arrive?", "submission_key": KEY}).encode()
    listener = socket.create_server(("127.0.0.1", 0))
    port: int = listener.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(client.app, log_level="error", lifespan="off"))
    thread = threading.Thread(target=server.run, kwargs={"sockets": [listener]})
    thread.start()
    try:
        head = (
            f"POST {COMMENTS.format(1)} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n"
            "Content-Type: application/json\r\nSec-Fetch-Site: none\r\n"
            f"Content-Length: {len(body)}\r\n\r\n"
        )
        with socket.create_connection(("127.0.0.1", port), timeout=time_limit(60)) as lost:
            lost.sendall(head.encode() + body)
            deadline = time.monotonic() + time_limit(60)
            while not (study.exists() and study.read_bytes().endswith(b"\n")):
                assert time.monotonic() < deadline, "the comment was not stored"
                time.sleep(0.01)
        again = httpx2.post(
            f"http://127.0.0.1:{port}{COMMENTS.format(1)}",
            content=body,
            headers={"Content-Type": "application/json", "Sec-Fetch-Site": "none"},
            timeout=time_limit(60),
        )
    finally:
        server.should_exit = True
        thread.join(timeout=time_limit(60))
    assert again.status_code == 200, again.text
    (stored,) = [json.loads(line) for line in study.read_text(encoding="utf-8").splitlines()]
    assert again.json()["comment_id"] == stored["comment_id"]
