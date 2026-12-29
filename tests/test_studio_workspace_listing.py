# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — One workspace never keeps the others off the project list

"""The project list shows every project that can be read, whatever happens to one of them.

The list used to take the lock of every workspace in turn. One project that another
process held for longer than the wait refused the whole list, although every other
project could be read. These cases hold a workspace from a real second process, move
workspaces while they are read and store documents that no version of Studio can use.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
import threading
from collections.abc import Iterator
from pathlib import Path

import pytest
from starlette.testclient import TestClient

from sc_neurocore.studio.app import create_app
from sc_neurocore.studio.project_paths import PROJECT_ROOT_ENV
from sc_neurocore.studio.workspace_store import WorkspaceStore
from tools.host_limits import time_limit

_HOLD = textwrap.dedent(
    """
    import sys
    from pathlib import Path
    from sc_neurocore.studio.workspace_lock import workspace_lock
    with workspace_lock(Path(sys.argv[1]), sys.argv[2]):
        print("held", flush=True)
        sys.stdin.read()
    """
)

_MOVE = textwrap.dedent(
    """
    import sys
    from pathlib import Path
    from sc_neurocore.studio.workspace_store import WorkspaceStore
    store = WorkspaceStore(root=Path(sys.argv[1]))
    print("moving", flush=True)
    for cycle in range(40):
        store.restore(store.delete("moving").name)
        store.save("moving", {"cycle": cycle}, expected_revision=cycle + 1)
    """
)


@pytest.fixture
def root(tmp_path: Path) -> Path:
    """Return the project root of one test.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Private directory of the test.

    Returns
    -------
    pathlib.Path
        Directory that the store creates.
    """
    return tmp_path / "projects"


@pytest.fixture
def client(root: Path) -> Iterator[TestClient]:
    """Serve the real application over the test's project root.

    Parameters
    ----------
    root : pathlib.Path
        Project root the application reads from its environment.

    Yields
    ------
    starlette.testclient.TestClient
        Client of the running application.
    """
    previous = os.environ.get(PROJECT_ROOT_ENV)
    os.environ[PROJECT_ROOT_ENV] = str(root)
    try:
        with TestClient(
            create_app(), base_url="http://127.0.0.1", headers={"sec-fetch-site": "none"}
        ) as application:
            yield application
    finally:
        if previous is None:
            del os.environ[PROJECT_ROOT_ENV]
        else:
            os.environ[PROJECT_ROOT_ENV] = previous


def _names(store: WorkspaceStore) -> list[object]:
    """Return the names on the list, in its order."""
    return [entry["name"] for entry in store.list_workspaces()]


def test_a_project_that_another_process_holds_is_listed_with_all_the_others(
    client: TestClient, root: Path
) -> None:
    """Answer the list completely while a second process keeps one project locked."""
    store = WorkspaceStore(root=root)
    for name in ("alpha", "busy", "zeta"):
        store.save(name, {"note": name}, expected_revision=None)
    saved = store.save("busy", {"note": "second"}, expected_revision=1)
    with subprocess.Popen(
        [sys.executable, "-c", _HOLD, str(root), "busy"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    ) as holder:
        assert holder.stdout is not None and holder.stdin is not None
        assert holder.stdout.readline().strip() == "held"

        response = client.get("/api/project/list")

        assert holder.poll() is None, "the project was no longer held when the list answered"
        holder.stdin.close()
        assert holder.wait(timeout=time_limit(300)) == 0
    assert response.status_code == 200
    projects = {entry["name"]: entry for entry in response.json()}
    assert list(projects) == ["alpha", "busy", "zeta"]
    assert [entry["revision"] for entry in projects.values()] == [1, 2, 1]
    assert projects["busy"]["revision_count"] == 2
    assert projects["busy"]["saved_at"] == saved.saved_at


def test_projects_that_move_while_they_are_listed_never_look_damaged(root: Path) -> None:
    """List a project completely or not at all while a process deletes, restores and saves it."""
    store = WorkspaceStore(root=root)
    still = store.save("still", {"note": "untouched"}, expected_revision=None)
    store.save("moving", {"cycle": -1}, expected_revision=None)
    with subprocess.Popen(
        [sys.executable, "-c", _MOVE, str(root)], stdout=subprocess.PIPE, text=True
    ) as mover:
        assert mover.stdout is not None
        assert mover.stdout.readline().strip() == "moving"
        while mover.poll() is None:
            projects = {entry["name"]: entry for entry in store.list_workspaces()}
            assert projects["still"]["saved_at"] == still.saved_at
            moving = projects.get("moving")
            if moving is not None:
                assert isinstance(moving["revision"], int)
                assert isinstance(moving["saved_at"], float)
        assert mover.returncode == 0
    assert {entry["name"]: entry["revision"] for entry in store.list_workspaces()} == {
        "moving": 41,
        "still": 1,
    }


def test_a_project_deleted_while_it_is_read_keeps_its_own_entry(root: Path) -> None:
    """Read one project to the end although another writer replaces it under its name."""
    store = WorkspaceStore(root=root)
    first = store.save("demo", {"note": "first"}, expected_revision=None, owner="alice")
    armed = threading.Event()
    replaced: list[int] = []

    def replace() -> None:
        """Delete the project and save a different one of another owner under its name."""
        writer = WorkspaceStore(root=root)
        writer.delete("demo")
        writer.save("demo", {"note": "other"}, expected_revision=None, owner="bob")
        replaced.append(1)

    def replace_before_the_head_is_read(event: str, arguments: tuple[object, ...]) -> None:
        """Let another writer finish between the opened directory and the first read in it."""
        if event == "open" and armed.is_set() and str(arguments[0]) == "head.json":
            armed.clear()
            writer = threading.Thread(target=replace)
            writer.start()
            writer.join()

    sys.addaudithook(replace_before_the_head_is_read)
    armed.set()
    listed = store.list_workspaces(actor="alice", is_admin=False)

    assert replaced == [1]
    assert listed == (
        {
            "name": "demo",
            "project_id": first.project_id,
            "revision": 1,
            "revision_count": 1,
            "saved_at": first.saved_at,
        },
    )
    assert store.list_workspaces(actor="alice", is_admin=False) == ()
    assert [entry["name"] for entry in store.list_workspaces(actor="bob", is_admin=False)] == [
        "demo"
    ]


@pytest.mark.parametrize(
    "saved_at",
    ['"yesterday"', "true", "null", "NaN", "-Infinity", "1" + "0" * 400],
    ids=["text", "boolean", "empty", "not-a-number", "infinite", "beyond-a-float"],
)
def test_a_project_with_an_unusable_time_is_listed_without_it(
    client: TestClient, root: Path, saved_at: str
) -> None:
    """Keep the list and the project's revision when the stored time is not a time."""
    store = WorkspaceStore(root=root)
    store.save("healthy", {"note": "kept"}, expected_revision=None)
    written = store.save("odd", {"note": "kept"}, expected_revision=None)
    path = root / "odd" / "revisions" / "1.json"
    text = path.read_text(encoding="utf-8")
    assert text.count(json.dumps(written.saved_at)) == 1
    path.write_bytes(text.replace(json.dumps(written.saved_at), saved_at).encode("utf-8"))

    response = client.get("/api/project/list")

    assert response.status_code == 200
    healthy, odd = response.json()
    assert (healthy["name"], healthy["revision"]) == ("healthy", 1)
    assert healthy["saved_at"] is not None
    assert (odd["name"], odd["revision"], odd["revision_count"]) == ("odd", 1, 1)
    assert odd["saved_at"] is None
    # The answer writes a number that is not finite as empty, so the store is asked as well.
    assert store.list_workspaces()[1]["saved_at"] is None


@pytest.mark.parametrize(
    ("recorded", "account"),
    [
        pytest.param("null", "None", id="empty"),
        pytest.param('""', "", id="blank"),
        pytest.param("7", "7", id="number"),
        pytest.param('["alice"]', "['alice']", id="several"),
        pytest.param('"local"', "local", id="unowned"),
    ],
)
def test_a_project_without_a_usable_owner_belongs_to_no_account(
    root: Path, recorded: str, account: str
) -> None:
    """Show a head that names no owner to an administrator and to no account, whatever its name."""
    store = WorkspaceStore(root=root)
    store.save("demo", {"note": "kept"}, expected_revision=None, owner="alice")
    path = root / "demo" / "head.json"
    text = path.read_text(encoding="utf-8")
    assert text.count('"alice"') == 1
    path.write_bytes(text.replace('"alice"', recorded).encode("utf-8"))

    for actor in (account, "alice"):
        assert store.list_workspaces(actor=actor, is_admin=False) == ()
        assert not store.owner_allowed("demo", actor=actor, is_admin=False)
    assert _names(store) == ["demo"]


def test_names_that_no_operation_can_address_are_left_out(root: Path) -> None:
    """Ignore files and directories whose name the store refuses, and leave them alone."""
    store = WorkspaceStore(root=root)
    store.save("demo", {"note": "kept"}, expected_revision=None)
    payload = json.dumps({"name": "a:b", "saved_at": 1.5, "version": "0.3.0", "state": {}})
    (root / "a:b.json").write_bytes(payload.encode("utf-8"))
    (root / "c:d").mkdir()
    (root / "notes.txt").write_bytes(b"not a project")

    assert _names(store) == ["demo"]
    assert (root / "a:b.json").read_bytes() == payload.encode("utf-8")
    assert (root / "c:d").is_dir()


def test_a_project_saved_before_revisions_is_listed_without_being_rewritten(root: Path) -> None:
    """Show the revision that the first opening makes, and write nothing for the list."""
    store = WorkspaceStore(root=root)
    payload = {"name": "old", "saved_at": 1.5, "version": "0.3.0", "state": {"note": "early"}}
    (root / "old.json").write_bytes(json.dumps(payload).encode("utf-8"))
    before = sorted(path.name for path in root.iterdir())

    listed = store.list_workspaces()

    entry = {"name": "old", "revision": 1, "revision_count": 1, "saved_at": 1.5}
    assert listed == ({**entry, "project_id": None},)
    assert sorted(path.name for path in root.iterdir()) == before
    assert store.list_workspaces(actor="alice", is_admin=False) == ()
    document, project_id = store.load_project("old")
    assert document["state"] == {"note": "early"}
    assert project_id is not None
    assert store.list_workspaces() == ({**entry, "project_id": project_id},)


def test_a_head_without_its_revisions_is_listed_as_damaged(root: Path) -> None:
    """Show a project whose revisions are gone, and skip directories that hold no head."""
    store = WorkspaceStore(root=root)
    store.save("emptied", {"note": "lost"}, expected_revision=None)
    (root / "emptied" / "revisions" / "1.json").unlink()
    (root / "emptied" / "revisions").rmdir()
    (root / "headless" / "head.json").mkdir(parents=True)
    (root / "unsaved").mkdir()

    assert store.list_workspaces() == (
        {
            "name": "emptied",
            "project_id": None,
            "revision": None,
            "revision_count": 0,
            "saved_at": None,
        },
    )


def test_the_depth_counts_only_revisions_that_can_be_read(root: Path) -> None:
    """Leave damaged revisions and foreign files out of the number of revisions."""
    store = WorkspaceStore(root=root)
    store.save("demo", {"note": "one"}, expected_revision=None)
    store.save("demo", {"note": "two"}, expected_revision=1)
    store.save("demo", {"note": "three"}, expected_revision=2)
    revisions = root / "demo" / "revisions"
    (revisions / "1.json").write_bytes(b'{"state":')
    (revisions / "draft.json").write_bytes((revisions / "2.json").read_bytes())
    (revisions / "4.txt").write_bytes((revisions / "2.json").read_bytes())

    (entry,) = store.list_workspaces()

    assert (entry["revision"], entry["revision_count"]) == (3, 2)
