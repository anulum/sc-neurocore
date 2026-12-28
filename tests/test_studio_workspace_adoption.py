# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests that adopting an old project file never costs a stored revision

"""Opening a project never writes a pre-revision file over a stored revision.

A project from before revisions is one flat file, and its first opening makes revision 1 of
it. Whether it had been opened before was judged by the head alone. When the head was lost and
the flat file still lay beside the project, every read and even a refused save wrote the old
file over revision 1. These cases take the head away, compare every stored file byte for byte
and repeat each operation in a new process, as after a restart.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from starlette.testclient import TestClient

from sc_neurocore.studio.workspace_store import (
    WorkspaceAccessDenied,
    WorkspaceConflict,
    WorkspaceRecoveryNeeded,
    WorkspaceStore,
)
from tests.test_studio_workspace_listing import client as client
from tests.test_studio_workspace_listing import root as root

from tools.host_limits import time_limit

_NEW = {"note": "new"}


def _listed_entry(store: WorkspaceStore) -> dict[str, object]:
    """Return the only listed project without its id, which follows from the stored bytes."""
    (entry,) = store.list_workspaces()
    return {field: value for field, value in entry.items() if field != "project_id"}


_OPERATIONS: dict[str, Callable[[WorkspaceStore], object]] = {
    "list": _listed_entry,
    "exists": lambda store: store.exists("demo"),
    "owner": lambda store: store.owner_allowed("demo", actor="alice", is_admin=False),
    "adopt": lambda store: store.adopt_legacy("demo"),
    "history": lambda store: [entry.revision for entry in store.revisions("demo")],
    "head": lambda store: store.head_revision("demo"),
    "load": lambda store: store.load("demo"),
    "export": lambda store: store.export_document("demo"),
    "fork": lambda store: store.fork("demo", "copy"),
    "save-as-new": lambda store: store.save("demo", _NEW, expected_revision=None),
    "save-on-one": lambda store: store.save("demo", _NEW, expected_revision=1),
}
_REFUSED = "WorkspaceRecoveryNeeded"
#: What each operation answers for a project with the given stored revisions and no head.
_ANSWERS: dict[str, Callable[[list[int]], object]] = {
    "list": lambda numbers: {
        "name": "demo",
        "revision": None,
        "revision_count": len(numbers),
        "saved_at": None,
    },
    "exists": lambda numbers: False,
    "owner": lambda numbers: False,
    "adopt": lambda numbers: False,
    "history": lambda numbers: numbers,
    **{name: lambda numbers: _REFUSED for name in ("head", "load", "export", "fork")},
    **{name: lambda numbers: _REFUSED for name in ("save-as-new", "save-on-one")},
}


def attempt(root: str, operation: str) -> object:
    """Run one operation on the project ``demo`` and return its answer or its refusal.

    Parameters
    ----------
    root : str
        Project root.
    operation : str
        Name of the operation.

    Returns
    -------
    object
        The answer, or the name of the exception the operation raised.
    """
    try:
        return _OPERATIONS[operation](WorkspaceStore(root=Path(root)))
    except (KeyError, ValueError) as refused:
        return type(refused).__name__


def _attempt_after_a_restart(root: str, operation: str) -> object:
    """Run the operation in a new Python process."""
    script = (
        "import json, sys; from tests.test_studio_workspace_adoption import attempt; "
        "print(json.dumps(attempt(*sys.argv[1:])))"
    )
    repository = Path(__file__).resolve().parents[1]
    finished = subprocess.run(
        [sys.executable, "-c", script, root, operation],
        cwd=repository,
        env={**os.environ, "PYTHONPATH": f"{repository / 'src'}{os.pathsep}{repository}"},
        capture_output=True,
        text=True,
        timeout=time_limit(120),
        check=False,
    )
    assert finished.returncode == 0, finished.stderr
    return json.loads(finished.stdout.splitlines()[-1])


def _write_flat(root: Path, note: str = "flat", saved_at: str = "1.5") -> Path:
    """Write a project as Studio stored it before revisions."""
    root.mkdir(parents=True, exist_ok=True)
    path = root / "demo.json"
    path.write_text(
        '{"name": "demo", "saved_at": %s, "version": "0.3.0", "state": {"note": "%s"}}'
        % (saved_at, note),
        encoding="utf-8",
    )
    return path


def _stored(root: Path) -> dict[str, bytes]:
    """Return every file of the project root but the locks, by its path."""
    return {
        str(path.relative_to(root)): path.read_bytes()
        for path in sorted(root.rglob("*"))
        if path.is_file() and ".locks" not in path.parts
    }


def _without_a_head(root: Path, numbers: list[int], *, damaged: bool = False) -> None:
    """Store the given revisions of a project whose head is gone."""
    store = WorkspaceStore(root=root)
    revisions = root / "demo" / "revisions"
    for number in range(max(numbers)):
        store.save("demo", {"note": f"kept {number + 1}"}, expected_revision=number or None)
    for path in revisions.iterdir():
        if int(path.stem) not in numbers:
            path.unlink()
        elif damaged:
            path.write_bytes(b'{"state":')
    (root / "demo" / "head.json").unlink()


@pytest.mark.parametrize("run", [attempt, _attempt_after_a_restart], ids=["running", "restarted"])
@pytest.mark.parametrize("numbers", [[1], [1, 2], [3]], ids=["first", "two", "only-a-later-one"])
@pytest.mark.parametrize("operation", list(_OPERATIONS))
def test_no_operation_writes_over_a_revision_that_no_head_names(
    root: Path, operation: str, numbers: list[int], run: Callable[[str, str], object]
) -> None:
    """Answer or refuse without a change to the revisions, the flat file or the head."""
    _without_a_head(root, numbers)
    _write_flat(root)
    before = _stored(root)

    answer = run(str(root), operation)

    assert _stored(root) == before
    assert answer == _ANSWERS[operation](numbers)


@pytest.mark.parametrize("operation", ["load", "save-as-new", "adopt", "history"])
def test_a_revision_that_cannot_be_read_is_not_replaced_either(root: Path, operation: str) -> None:
    """Keep a damaged revision 1, which may still be repaired, beside a readable flat file."""
    _without_a_head(root, [1], damaged=True)
    _write_flat(root)
    before = _stored(root)

    answer = attempt(str(root), operation)

    assert _stored(root) == before
    assert answer == ([] if operation == "history" else _ANSWERS[operation]([1]))


def test_the_application_names_the_project_that_needs_recovery(
    client: TestClient, root: Path
) -> None:
    """Refuse to choose a revision, offer the stored ones and let one be saved elsewhere."""
    _without_a_head(root, [1, 3])
    _write_flat(root)
    before = _stored(root)
    detail = {
        "error": "workspace_recovery_needed",
        "reason": "the workspace holds stored revisions (2) but no record of which one is "
        "current; open a revision by its number and save it under another name. "
        "Nothing was changed.",
        "revisions": [1, 3],
    }

    (listed,) = client.get("/api/project/list").json()
    assert (listed["revision"], listed["revision_count"], listed["saved_at"]) == (None, 2, None)
    loaded = client.get("/api/project/load/demo")
    assert (loaded.status_code, loaded.json()["detail"]) == (409, detail)
    for expected in (None, 1, 3):
        saved = client.post(
            "/api/project/save",
            json={"name": "demo", "state": _NEW, "expected_revision": expected},
        )
        assert (saved.status_code, saved.json()["detail"]) == (409, detail)
    datasets = client.get("/api/project/demo/datasets")
    assert (datasets.status_code, datasets.json()["detail"]) == (409, detail)
    history = client.get("/api/project/demo/revisions").json()["revisions"]
    assert [entry["revision"] for entry in history] == [1, 3]
    assert client.get("/api/project/load/demo?revision=3").json()["state"] == {"note": "kept 3"}
    assert _stored(root) == before

    forked = client.post("/api/project/demo/fork", json={"new_name": "recovered", "revision": 3})
    assert forked.status_code == 200, forked.text
    assert client.get("/api/project/load/recovered").json()["state"] == {"note": "kept 3"}
    assert {name: text for name, text in _stored(root).items() if name in before} == before


def test_deleting_and_restoring_a_project_without_a_head_keeps_its_revisions(root: Path) -> None:
    """Move the revisions as they are, and do not adopt the flat file afterwards."""
    _without_a_head(root, [1, 2])
    flat = _write_flat(root).read_bytes()
    before = {path: text for path, text in _stored(root).items() if path != "demo.json"}
    store = WorkspaceStore(root=root)

    token = store.delete("demo").name

    assert store.list_workspaces() == ()
    assert store.restore(token) == "demo"
    assert _stored(root) == {**before, "demo.json": flat}
    with pytest.raises(WorkspaceRecoveryNeeded) as refused:
        store.load("demo")
    assert refused.value.revisions == (1, 2)


def test_a_project_without_a_head_belongs_to_no_account(root: Path) -> None:
    """Show nothing of it to an account, whose save of that name is refused as before."""
    _without_a_head(root, [1, 2])
    _write_flat(root)
    before = _stored(root)
    store = WorkspaceStore(root=root)

    assert store.list_workspaces(actor="alice", is_admin=False) == ()
    for read in (store.load, store.revisions, store.export_document):
        with pytest.raises(KeyError):
            read("demo", actor="alice", is_admin=False)
    with pytest.raises(KeyError):
        store.load("demo", revision=1, actor="alice", is_admin=False)
    with pytest.raises(WorkspaceAccessDenied):
        store.save("demo", _NEW, expected_revision=None, actor="alice", is_admin=False)
    assert _stored(root) == before


@pytest.mark.parametrize("saved_at", ["1.5", '"unknown"'], ids=["dated", "undated"])
def test_an_adoption_that_ended_before_the_head_is_finished(root: Path, saved_at: str) -> None:
    """Name the stored revision 1 as current when it is the one made of the flat file."""
    _write_flat(root, saved_at=saved_at)
    first = WorkspaceStore(root=root, clock=lambda: 10.0)
    assert first.adopt_legacy("demo") is True
    stored = root / "demo" / "revisions" / "1.json"
    stored.write_text(json.dumps(json.loads(stored.read_text()), indent=3), encoding="utf-8")
    complete = _stored(root)
    (root / "demo" / "head.json").unlink()
    later = WorkspaceStore(root=root, clock=lambda: 20.0)
    (listed,) = later.list_workspaces()
    assert (listed["revision"], listed["revision_count"]) == (1, 1)

    assert later.load("demo")["state"] == {"note": "flat"}

    assert _stored(root) == complete
    assert later.save("demo", _NEW, expected_revision=1).revision == 2


def test_an_adopted_project_is_not_taken_back_to_its_first_revision(root: Path) -> None:
    """Refuse when later saves followed the adoption, although the first revision matches."""
    _write_flat(root)
    store = WorkspaceStore(root=root)
    assert store.adopt_legacy("demo") is True
    store.save("demo", _NEW, expected_revision=1)
    (root / "demo" / "head.json").unlink()
    before = _stored(root)

    assert attempt(str(root), "load") == _REFUSED
    assert attempt(str(root), "save-on-one") == _REFUSED
    assert _stored(root) == before
    assert store.load("demo", revision=2)["state"] == _NEW


@pytest.mark.parametrize("change", ["flat file", "revision"])
def test_a_first_revision_from_another_file_is_not_taken_for_the_adopted_one(
    root: Path, change: str
) -> None:
    """Refuse when the flat file was replaced since, or the revision was saved on its own."""
    if change == "flat file":
        _write_flat(root, note="original")
        assert WorkspaceStore(root=root).adopt_legacy("demo") is True
        (root / "demo" / "head.json").unlink()
        _write_flat(root, note="an older backup")
    else:
        _without_a_head(root, [1])
        _write_flat(root, note="kept 1")
    before = _stored(root)

    assert attempt(str(root), "load") == _REFUSED
    assert _stored(root) == before


@pytest.mark.parametrize(
    ("adopted", "beside"),
    [
        ('{"gain": 1}', '{"gain": true}'),
        ('{"gain": 1}', '{"gain": 1.0}'),
        ('{"on": [false]}', '{"on": [0]}'),
        ('{"gain": 1}', '{"gain": NaN}'),
    ],
    ids=["boolean", "real", "nested", "not-a-number"],
)
def test_a_file_that_python_takes_for_equal_is_still_another_file(
    root: Path, adopted: str, beside: str
) -> None:
    """Finish an adoption only for the very same values, with their types."""
    flat = _write_flat(root)
    document = flat.read_text(encoding="utf-8")
    flat.write_text(document.replace('{"note": "flat"}', adopted), encoding="utf-8")
    assert WorkspaceStore(root=root).adopt_legacy("demo") is True
    (root / "demo" / "head.json").unlink()
    flat.write_text(document.replace('{"note": "flat"}', beside), encoding="utf-8")
    before = _stored(root)

    assert attempt(str(root), "load") == _REFUSED
    assert _stored(root) == before


@pytest.mark.parametrize("beside", ["2.5", '"unknown"'], ids=["another-time", "no-time"])
def test_the_time_of_the_file_counts_when_it_records_one(root: Path, beside: str) -> None:
    """Refuse a file saved at another time, and accept one that never recorded a time."""
    _write_flat(root)
    assert WorkspaceStore(root=root).adopt_legacy("demo") is True
    (root / "demo" / "head.json").unlink()
    _write_flat(root, saved_at=beside)

    answer = attempt(str(root), "head")

    assert answer == (1 if beside == '"unknown"' else _REFUSED)
    assert (root / "demo" / "head.json").exists() is (beside == '"unknown"')


def test_a_first_save_that_died_before_its_head_is_shown_and_continued(
    client: TestClient, root: Path
) -> None:
    """List what the first save stored, open it by number and number the next save above it."""
    _without_a_head(root, [1])

    (listed,) = client.get("/api/project/list").json()
    assert (listed["revision"], listed["revision_count"]) == (None, 1)
    refused = client.get("/api/project/load/demo")
    assert (refused.status_code, refused.json()["detail"]["revisions"]) == (409, [1])
    assert client.get("/api/project/load/demo?revision=1").json()["state"] == {"note": "kept 1"}
    stored = (root / "demo" / "revisions" / "1.json").read_bytes()

    saved = client.post("/api/project/save", json={"name": "demo", "state": _NEW})

    assert (saved.status_code, saved.json()["revision"]) == (200, 2)
    assert (root / "demo" / "revisions" / "1.json").read_bytes() == stored
    assert client.get("/api/project/load/demo").json()["state"] == _NEW


@settings(max_examples=30, deadline=None)
@given(
    names=st.sets(st.sampled_from(["1.json", "2.json", "5.json", "01.json", "².json", "x.json"])),
    flat=st.booleans(),
    head=st.sampled_from([None, b'{"state":', b"kept"]),
    operations=st.lists(st.sampled_from(list(_OPERATIONS)), min_size=1, max_size=5),
)
def test_no_sequence_of_operations_changes_a_stored_revision(
    tmp_path_factory: pytest.TempPathFactory,
    names: set[str],
    flat: bool,
    head: bytes | None,
    operations: list[str],
) -> None:
    """Only ever add files to the revisions, whatever is stored and whatever is asked."""
    root = tmp_path_factory.mktemp("projects")
    store = WorkspaceStore(root=root)
    store.save("demo", {"note": "first"}, expected_revision=None)
    revisions = root / "demo" / "revisions"
    first = (revisions / "1.json").read_bytes()
    (revisions / "1.json").unlink()
    for name in names:
        (revisions / name).write_bytes(first)
    if head is None:
        (root / "demo" / "head.json").unlink()
    elif head != b"kept":
        (root / "demo" / "head.json").write_bytes(head)
    if flat:
        _write_flat(root)
    before = {
        name: text for name, text in _stored(root).items() if name != str(Path("demo", "head.json"))
    }

    for operation in operations:
        answer: Any = None
        try:
            answer = _OPERATIONS[operation](store)
        except (KeyError, IndexError, ValueError, WorkspaceConflict) as refused:
            answer = refused
        assert answer is not None or operation == "head"

    after = _stored(root)
    assert {name: after.get(name) for name in before} == before
