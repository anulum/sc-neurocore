# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests that a stored revision is read only where it belongs

"""A revision file is taken only for the project and the number that it states itself.

A copy of revision 1 in the place of revision 2, or a revision of another project, reads as a
sound document. Only the explicit load compared the project name, and nothing compared the
number, so the history, the export, a fork and a review comment took the file for what its
place said. These cases put such a file in the place of the current revision and ask every
route for it.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from starlette.testclient import TestClient

from tests.test_studio_workspace_listing import client as client
from tests.test_studio_workspace_listing import root as root

_COMMENT = {"body": "Looks right."}
_WITHOUT = object()


def _save(client: TestClient, name: str, note: str, expected: int | None) -> None:
    """Save one revision through the application."""
    saved = client.post(
        "/api/project/save",
        json={"name": name, "state": {"note": note}, "expected_revision": expected},
    )
    assert saved.status_code == 200, saved.text


@pytest.fixture
def current(client: TestClient, root: Path) -> Path:
    """Return the file of revision 2 of ``demo``, which has a comment, beside a sound project."""
    _save(client, "demo", "first", None)
    _save(client, "demo", "second", 1)
    _save(client, "other", "foreign first", None)
    _save(client, "other", "foreign second", 1)
    posted = client.post("/api/project/demo/revisions/2/comments", json=_COMMENT)
    assert posted.status_code == 200, posted.text
    return root / "demo" / "revisions" / "2.json"


def _renumbered(current: Path) -> bytes:
    """Return revision 1 of the same project."""
    return (current.parent / "1.json").read_bytes()


def _foreign(current: Path) -> bytes:
    """Return revision 2 of another project."""
    return (current.parents[2] / "other" / "revisions" / "2.json").read_bytes()


def _stating(**fields: object) -> Callable[[Path], bytes]:
    """Return a writer of the same revision with some fields changed or left out."""

    def change(current: Path) -> bytes:
        document: dict[str, Any] = {**json.loads(current.read_bytes()), **fields}
        kept = {field: value for field, value in document.items() if value is not _WITHOUT}
        return json.dumps(kept).encode("utf-8")

    return change


@pytest.mark.parametrize(
    "replacement",
    [
        _renumbered,
        _foreign,
        _stating(revision=True),
        _stating(revision=2.0),
        _stating(revision="2"),
        _stating(revision=None),
        _stating(revision=_WITHOUT),
        _stating(revision=_WITHOUT, migrated_from=None),
        _stating(name="other"),
        _stating(name=None),
        _stating(name=_WITHOUT),
        _stating(schema_version=_WITHOUT),
        _stating(schema_version=None),
        _stating(schema_version=_WITHOUT, revision=1),
        _stating(schema_version=_WITHOUT, schema_number=_WITHOUT, revision=1.5),
        _stating(schema_version=_WITHOUT, schema_number=_WITHOUT, revision=_WITHOUT),
    ],
    ids=[
        "renumbered",
        "foreign",
        "boolean-number",
        "real-number",
        "text-number",
        "null-number",
        "no-number",
        "no-number-but-an-origin",
        "other-name",
        "null-name",
        "no-name",
        "no-schema",
        "null-schema",
        "no-schema-and-renumbered",
        "no-schema-and-a-fraction",
        "only-a-parent",
    ],
)
def test_no_route_takes_a_revision_for_what_its_place_says(
    client: TestClient, root: Path, current: Path, replacement: Callable[[Path], bytes]
) -> None:
    """Refuse the misplaced file everywhere and keep its neighbours, as the list says."""
    current.write_bytes(replacement(current))
    before = {path: path.read_bytes() for path in root.rglob("*.json*") if path.is_file()}

    listed = {entry["name"]: entry for entry in client.get("/api/project/list").json()}
    history = client.get("/api/project/demo/revisions").json()["revisions"]
    refused = [
        client.get("/api/project/load/demo"),
        client.get("/api/project/load/demo?revision=2"),
        client.get("/api/project/demo/export"),
        client.get("/api/project/demo/export?revision=2"),
        client.post("/api/project/demo/fork", json={"new_name": "copy"}),
        client.post("/api/project/demo/fork", json={"new_name": "copy", "revision": 2}),
        client.post(
            "/api/project/demo/branch-refused-edit", json={"state": {}, "base_revision": 2}
        ),
    ]
    reviews = [
        client.get("/api/project/demo/comments"),
        client.post("/api/project/demo/revisions/2/comments", json=_COMMENT),
    ]

    assert (listed["demo"]["revision"], listed["demo"]["revision_count"]) == (None, 1)
    assert (listed["other"]["revision"], listed["other"]["revision_count"]) == (2, 2)
    assert [entry["revision"] for entry in history] == [1]
    assert [answer.status_code for answer in refused] == [422] * len(refused)
    for answer in refused:
        detail = answer.json()["detail"]
        assert detail["error"] == "workspace_unreadable"
        assert detail["reason"].startswith("revision 2 cannot be opened: the workspace ")
        assert detail["reason"].endswith(" Nothing was changed.")
    assert [answer.status_code for answer in reviews] == [422, 422]
    for answer in reviews:
        assert answer.json()["detail"]["reason"].startswith(
            "revision 2, which the review is about, cannot be read."
        )
    assert client.get("/api/project/load/demo?revision=1").json()["state"] == {"note": "first"}
    assert client.get("/api/project/demo/comments?revision=1").json()["comments"] == []
    after = {path: path.read_bytes() for path in root.rglob("*.json*") if path.is_file()}
    assert after == before


@pytest.mark.parametrize(
    ("replacement", "reason"),
    [
        (
            _stating(schema_version="studio.workspace.v99"),
            "the workspace has another schema than studio.workspace.v1, which this build reads. "
            "Upgrade the package rather than downgrading the workspace",
        ),
        (
            _stating(schema_number=99),
            "the workspace has a later schema number than 1, the last that this build reads. "
            "Upgrade the package rather than downgrading the workspace",
        ),
        (
            lambda _: b'{"state":',
            "the workspace revision is not valid JSON (Expecting value)",
        ),
        (_foreign, "the workspace revision holds an inconsistent project name"),
    ],
    ids=["other-schema", "later-schema", "cut-short", "foreign"],
)
def test_a_person_learns_why_a_project_does_not_open(
    client: TestClient, current: Path, replacement: Callable[[Path], bytes], reason: str
) -> None:
    """Say what is wrong with the stored revision, not that the request was invalid."""
    current.write_bytes(replacement(current))

    refused = client.get("/api/project/load/demo")

    assert (refused.status_code, refused.json()) == (
        422,
        {
            "detail": {
                "error": "workspace_unreadable",
                "reason": f"revision 2 cannot be opened: {reason}. Nothing was changed.",
            }
        },
    )


def test_a_misplaced_revision_is_not_built_upon_but_saved_after(
    client: TestClient, root: Path, current: Path
) -> None:
    """Number the next save above the misplaced file and make it the current revision."""
    misplaced = _foreign(current)
    current.write_bytes(misplaced)

    _save(client, "demo", "third", 2)

    (listed,) = [
        entry for entry in client.get("/api/project/list").json() if entry["name"] == "demo"
    ]
    assert (listed["revision"], listed["revision_count"]) == (3, 2)
    assert client.get("/api/project/load/demo").json()["state"] == {"note": "third"}
    assert current.read_bytes() == misplaced


@pytest.mark.parametrize("name", ["demo", None, _WITHOUT], ids=["own", "null", "none"])
def test_a_payload_from_before_revisions_is_taken_by_its_place(
    client: TestClient, current: Path, name: object
) -> None:
    """Read a file that states no number because its format had none."""
    document: dict[str, Any] = {"name": name, "saved_at": 1.0, "state": {"note": "old"}}
    if name is _WITHOUT:
        del document["name"]
    current.write_text(json.dumps(document), encoding="utf-8")

    loaded = client.get("/api/project/load/demo")

    assert (loaded.status_code, loaded.json()["state"]) == (200, {"note": "old"})
    history = client.get("/api/project/demo/revisions").json()["revisions"]
    assert [entry["revision"] for entry in history] == [1, 2]


def test_a_payload_from_before_revisions_of_another_project_is_refused(
    client: TestClient, current: Path
) -> None:
    """Compare the name of a payload that states one."""
    current.write_text('{"name": "other", "state": {"note": "old"}}', encoding="utf-8")

    assert client.get("/api/project/load/demo").status_code == 422
    assert client.get("/api/project/demo/export").status_code == 422
