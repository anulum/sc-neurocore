# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of which files are revisions of a stored workspace

"""The project list, the history and the next save agree on what is stored.

Each of them used to read the names in a project's directory in its own way. A copy named
``02.json`` was counted by the list, missing from the history and reserved a number; a file
named with a superscript digit refused the history and every further save. These cases put
such files beside real revisions, damage what single files record, and ask the running
application.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from starlette.testclient import TestClient

from sc_neurocore.studio.workspace_store import WorkspaceStore, state_digest
from tests.test_studio_workspace_listing import client as client
from tests.test_studio_workspace_listing import root as root

_UNUSABLE_TIMES = ['"unknown"', "true", "null", "NaN", "-Infinity", "1" + "0" * 400]
_UNUSABLE_TIME_IDS = ["text", "boolean", "empty", "not-a-number", "infinite", "beyond-a-float"]


def _save(client: TestClient, name: str, note: str, expected: int | None) -> int:
    """Save one state through the application and return the number of its revision."""
    response = client.post(
        "/api/project/save",
        json={"name": name, "state": {"note": note}, "expected_revision": expected},
    )
    assert response.status_code == 200, response.text
    revision: int = response.json()["revision"]
    return revision


def _listed(client: TestClient, name: str) -> dict[str, Any]:
    """Return the entry of one project on the list."""
    response = client.get("/api/project/list")
    assert response.status_code == 200, response.text
    (entry,) = [entry for entry in response.json() if entry["name"] == name]
    return dict(entry)


def _history(client: TestClient, name: str) -> list[dict[str, Any]]:
    """Return the stored revisions of one project, oldest first."""
    response = client.get(f"/api/project/{name}/revisions")
    assert response.status_code == 200, response.text
    revisions: list[dict[str, Any]] = response.json()["revisions"]
    return revisions


def _record(path: Path, field: str, value: str) -> None:
    """Replace the value of one field in a stored document by JSON text."""
    document = json.loads(path.read_text(encoding="utf-8"))
    assert field in document
    document[field] = "the value to replace"
    text = json.dumps(document)
    path.write_bytes(text.replace('"the value to replace"', value).encode("utf-8"))


def _with_number(stored: bytes, number: int) -> bytes:
    """Return the text of a stored revision that states another number."""
    document = json.loads(stored)
    document["revision"] = number
    return json.dumps(document).encode("utf-8")


@pytest.mark.parametrize(
    "stray",
    ["02.json", "01.json", "0.json", "00.json", "-1.json", "+2.json", "1_0.json", " 2.json"]
    + ["².json", "٢.json", "2.JSON", "2.json.bak", "2", ".json", "copy.json"],
)
def test_a_file_the_store_does_not_write_is_no_revision(
    client: TestClient, root: Path, stray: str
) -> None:
    """Leave a copy with another name alone: it is not listed, not opened and takes no number."""
    assert _save(client, "demo", "first", None) == 1
    revisions = root / "demo" / "revisions"
    copied = (revisions / "1.json").read_bytes()
    (revisions / stray).write_bytes(copied)

    assert _listed(client, "demo")["revision_count"] == 1
    assert [entry["revision"] for entry in _history(client, "demo")] == [1]
    for number in (-1, 0, 2):
        assert client.get(f"/api/project/load/demo?revision={number}").status_code == 404

    assert _save(client, "demo", "second", 1) == 2
    assert _listed(client, "demo")["revision_count"] == 2
    assert [entry["revision"] for entry in _history(client, "demo")] == [1, 2]
    assert client.get("/api/project/load/demo").json()["state"] == {"note": "second"}
    assert (revisions / stray).read_bytes() == copied


def test_a_revision_that_no_head_names_keeps_its_number(client: TestClient, root: Path) -> None:
    """Show the revision of a writer that died before the head, and never write over it."""
    _save(client, "demo", "first", None)
    revisions = root / "demo" / "revisions"
    orphan = _with_number((revisions / "1.json").read_bytes().replace(b"first", b"orphaned"), 7)
    (revisions / "7.json").write_bytes(orphan)

    listed = _listed(client, "demo")
    assert (listed["revision"], listed["revision_count"]) == (1, 2)
    assert [entry["revision"] for entry in _history(client, "demo")] == [1, 7]
    assert client.get("/api/project/load/demo?revision=7").json()["state"] == {"note": "orphaned"}
    assert _save(client, "demo", "second", 1) == 8
    assert (revisions / "7.json").read_bytes() == orphan


def test_a_name_without_a_project_has_no_revision(root: Path) -> None:
    """Answer about a name that was never saved, and store nothing for the question."""
    store = WorkspaceStore(root=root)

    assert not store.exists("absent")
    assert store.head_revision("absent") is None
    assert store.revisions("absent") == ()
    with pytest.raises(KeyError):
        store.revisions("absent", actor="ada", is_admin=False)

    assert not store.workspace_dir("absent").exists()
    assert store.list_workspaces() == ()


@settings(max_examples=40, deadline=None)
@given(
    names=st.sets(
        st.one_of(
            st.integers(min_value=-3, max_value=120).map(lambda number: f"{number}.json"),
            st.integers(min_value=0, max_value=120).map(lambda number: f"0{number}.json"),
            st.text(alphabet="0123²٣५ab+_ ", min_size=1, max_size=4).map("{}.json".format),
        ),
        max_size=8,
    )
)
def test_list_history_and_next_save_agree_for_any_file_names(
    tmp_path_factory: pytest.TempPathFactory, names: set[str]
) -> None:
    """Count, show and number exactly the files that carry a number as the store writes it."""
    store = WorkspaceStore(root=tmp_path_factory.mktemp("projects"))
    store.save("demo", {"note": "first"}, expected_revision=None)
    revisions = store.root / "demo" / "revisions"
    first = (revisions / "1.json").read_bytes()
    for name in names:
        (revisions / name).write_bytes(first)
    written = [number for number in range(1, 10_000) if f"{number}.json" in names | {"1.json"}]
    for number in written:
        (revisions / f"{number}.json").write_bytes(_with_number(first, number))

    (listed,) = store.list_workspaces()

    assert listed["revision_count"] == len(written)
    assert [entry.revision for entry in store.revisions("demo")] == written
    assert store.save("demo", {}, expected_revision=1).revision == max(written) + 1


@pytest.mark.parametrize("saved_at", _UNUSABLE_TIMES, ids=_UNUSABLE_TIME_IDS)
def test_a_revision_with_an_unusable_time_stays_in_the_history_without_it(
    client: TestClient, root: Path, saved_at: str
) -> None:
    """Report no time, as the list does, instead of refusing the history or naming 1970."""
    _save(client, "demo", "first", None)
    _save(client, "demo", "second", 1)
    _record(root / "demo" / "revisions" / "1.json", "saved_at", saved_at)

    odd, sound = _history(client, "demo")

    assert (odd["revision"], odd["saved_at"]) == (1, None)
    assert odd["state_sha256"] == state_digest({"note": "first"})
    assert (sound["revision"], sound["parent"]) == (2, 1)
    assert sound["saved_at"] == _listed(client, "demo")["saved_at"] is not None
    # The answer writes a number that is not finite as empty, so the store is asked as well.
    assert WorkspaceStore(root=root).revisions("demo")[0].saved_at is None


@pytest.mark.parametrize("saved_at", _UNUSABLE_TIMES, ids=_UNUSABLE_TIME_IDS)
def test_a_project_saved_before_revisions_opens_without_a_usable_time(
    root: Path, saved_at: str
) -> None:
    """Date the adopted revision by its adoption and leave the original file as it is."""
    store = WorkspaceStore(root=root, clock=lambda: 1234.5)
    flat = root / "early.json"
    flat.write_text(
        '{"name": "early", "saved_at": %s, "version": "0.3.0", "state": {"note": "kept"}}'
        % saved_at,
        encoding="utf-8",
    )
    original = flat.read_bytes()
    assert [entry["saved_at"] for entry in store.list_workspaces()] == [None]

    assert store.load("early")["state"] == {"note": "kept"}

    assert [entry["saved_at"] for entry in store.list_workspaces()] == [1234.5]
    assert [entry.saved_at for entry in store.revisions("early")] == [1234.5]
    assert flat.read_bytes() == original


def test_a_project_saved_before_revisions_keeps_its_recorded_time(root: Path) -> None:
    """Date the adopted revision by the time that the original file records, also by zero."""
    store = WorkspaceStore(root=root, clock=lambda: 1234.5)
    for name, saved_at in (("early", 0), ("later", 99.5)):
        document: dict[str, object] = {"name": name, "saved_at": saved_at, "state": {}}
        (root / f"{name}.json").write_text(json.dumps(document), encoding="utf-8")

        assert store.load(name)["saved_at"] == saved_at


@pytest.mark.parametrize(
    "damage",
    [b'{"state": {"seed": ' + b"9" * 5000 + b"}}", b'{"state": ' + b"[" * 1_000_000],
    ids=["number-too-long", "nested-too-deeply"],
)
def test_a_file_beyond_the_limits_of_the_reader_hides_only_itself(
    client: TestClient, root: Path, damage: bytes
) -> None:
    """Keep the list and the history of every project when one file cannot be read."""
    _save(client, "affected", "first", None)
    _save(client, "affected", "second", 1)
    _save(client, "healthy", "only", None)
    path = root / "affected" / "revisions" / "1.json"
    path.write_bytes(damage)

    assert _listed(client, "healthy")["revision_count"] == 1
    listed = _listed(client, "affected")
    assert (listed["revision"], listed["revision_count"]) == (2, 1)
    assert [entry["revision"] for entry in _history(client, "affected")] == [2]
    refused = client.get("/api/project/load/affected?revision=1")
    reason = (
        "revision 1 cannot be opened: the workspace revision holds a number too long or data "
        "nested too deeply to read. Nothing was changed."
    )
    assert (refused.status_code, refused.json()) == (
        422,
        {"detail": {"error": "workspace_unreadable", "reason": reason}},
    )
    assert path.read_bytes() == damage


def test_a_state_without_a_canonical_form_stays_in_the_history_without_a_digest(
    client: TestClient, root: Path
) -> None:
    """Show a revision that is stored although no digest of its state exists."""
    _save(client, "demo", "first", None)
    _save(client, "demo", "second", 1)
    _record(root / "demo" / "revisions" / "1.json", "state", '{"gain": Infinity}')

    assert _listed(client, "demo")["revision_count"] == 2
    assert [(entry["revision"], entry["state_sha256"]) for entry in _history(client, "demo")] == [
        (1, None),
        (2, state_digest({"note": "second"})),
    ]
    assert client.get("/api/project/load/demo").json()["state"] == {"note": "second"}


def test_one_state_has_one_digest_wherever_it_is_named(client: TestClient) -> None:
    """Compare the answers to a save, to loading, to a comment, and the history."""
    states: list[dict[str, Any]] = [
        {"note": "prvý krok", "gain": 0.1, "layers": [{"b": 1, "a": None}]},
        {"note": "second", "gain": 1e-7, "layers": []},
    ]
    for number, state in enumerate(states, start=1):
        document = {"name": "demo", "state": state, "expected_revision": number - 1 or None}
        saved = client.post("/api/project/save", json=document)
        assert saved.status_code == 200, saved.text
        loaded = client.get(f"/api/project/load/demo?revision={number}").json()
        comment = client.post(
            f"/api/project/demo/revisions/{number}/comments", json={"body": "Agreed."}
        )
        named = [
            answer["state_sha256"]
            for answer in (saved.json(), loaded, comment.json(), _history(client, "demo")[-1])
        ]
        assert named == [state_digest(state)] * 4


def test_a_linked_directory_of_revisions_is_counted_as_it_is_read(
    client: TestClient, root: Path, tmp_path: Path
) -> None:
    """Follow a link to the revisions in the list as the history and the reader do."""
    _save(client, "demo", "first", None)
    moved = tmp_path / "elsewhere"
    (root / "demo" / "revisions").rename(moved)
    (root / "demo" / "revisions").symlink_to(moved, target_is_directory=True)

    listed = _listed(client, "demo")
    assert (listed["revision"], listed["revision_count"]) == (1, 1)
    assert [entry["revision"] for entry in _history(client, "demo")] == [1]


@pytest.mark.parametrize(
    ("stamp", "deleted_at"),
    [("1500", 1.5), ("1500-0a1b", 1.5), ("²", None), ("01500", None), ("yesterday", None)],
)
def test_a_deleted_project_names_its_time_only_if_the_store_wrote_it(
    client: TestClient, root: Path, stamp: str, deleted_at: float | None
) -> None:
    """Keep the list of deleted projects when a directory in it has another name."""
    _save(client, "demo", "first", None)
    listed = _listed(client, "demo")
    (root / ".trash").mkdir()
    (root / "demo").rename(root / ".trash" / f"demo.{stamp}")

    response = client.get("/api/project/deleted")

    assert response.status_code == 200, response.text
    assert response.json()["deleted"] == [
        {
            "deleted_at": deleted_at,
            "name": "demo",
            "project_id": listed["project_id"],
            "revision": 1,
            "saved_at": listed["saved_at"],
            "token": f"demo.{stamp}",
        }
    ]


def test_reading_damaged_projects_leaves_no_file_open(client: TestClient, root: Path) -> None:
    """Close every directory that the list or a history opens, whatever it finds there."""
    _save(client, "sound", "one", None)
    _save(client, "damaged", "one", None)
    (root / "damaged" / "revisions" / "1.json").write_bytes(b'{"state":')
    store = WorkspaceStore(root=root)
    store.list_workspaces()
    before = sorted(os.listdir("/dev/fd"))

    for _ in range(5):
        assert len(store.list_workspaces()) == 2
        assert (len(store.revisions("sound")), len(store.revisions("damaged"))) == (1, 0)

    assert sorted(os.listdir("/dev/fd")) == before


def test_a_file_in_the_place_of_the_revisions_holds_none(client: TestClient, root: Path) -> None:
    """List the project without a revision, and its neighbour as it is."""
    _save(client, "sound", "one", None)
    _save(client, "damaged", "one", None)
    revisions = root / "damaged" / "revisions"
    (revisions / "1.json").unlink()
    revisions.rmdir()
    revisions.write_bytes(b"not a directory")

    entry = _listed(client, "damaged")

    assert (entry["revision"], entry["revision_count"]) == (None, 0)
    assert _history(client, "damaged") == []
    assert _listed(client, "sound")["revision_count"] == 1
    assert revisions.read_bytes() == b"not a directory"
