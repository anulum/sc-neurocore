# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Contracts of the owners of stored Studio projects

"""Hold the assignment of a project to an account to one changed file and to its refusals."""

from __future__ import annotations

from pathlib import Path

import pytest

from sc_neurocore.studio.workspace_ownership import (
    OwnerAssignment,
    WorkspaceOwnerChanged,
    WorkspaceOwnerRefused,
    assign_workspace_owner,
    workspace_owners,
)
from sc_neurocore.studio.workspace_schema import WorkspaceSchemaError
from sc_neurocore.studio.workspace_store import WorkspaceReplaced, WorkspaceStore
from tests.studio_projects_4_2_0 import lay_out


@pytest.fixture
def store(tmp_path: Path) -> WorkspaceStore:
    """Open the projects of a server 4.2.0."""
    lay_out(tmp_path / "projects")
    return WorkspaceStore(root=tmp_path / "projects")


def _files(root: Path) -> dict[str, bytes]:
    """Return the bytes of every file of the projects."""
    return {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in root.rglob("*")
        if path.is_file() and ".locks" not in path.parts
    }


def test_an_assignment_changes_the_head_and_nothing_else(store: WorkspaceStore) -> None:
    """The revisions, the comments, the other projects and the trash keep their bytes."""
    before = _files(store.root)

    assert assign_workspace_owner(store, "study", "alice") == OwnerAssignment(
        "study", "alice", None, changed=True
    )

    after = _files(store.root)
    assert {place for place in after if before.get(place) != after[place]} == {"study/head.json"}
    assert store.load("study", actor="alice", is_admin=False)["state"] == {"note": "study two"}
    assert not store.owner_allowed("study", actor="bob", is_admin=False)


def test_a_repeated_assignment_writes_nothing(store: WorkspaceStore) -> None:
    """The second call answers with the owner on record."""
    assign_workspace_owner(store, "study", "alice")
    head = store.workspace_dir("study") / "head.json"
    written = head.stat().st_mtime_ns

    announced: list[str | None] = []
    again = assign_workspace_owner(store, "study", "alice", before_write=announced.append)

    assert announced == []
    assert again == OwnerAssignment("study", "alice", "alice", changed=False)
    assert head.stat().st_mtime_ns == written


def test_an_owned_project_changes_hands_only_from_the_named_owner(store: WorkspaceStore) -> None:
    """Whoever takes a project from an account has to name the account."""
    assign_workspace_owner(store, "study", "alice")

    with pytest.raises(WorkspaceOwnerChanged, match="belongs to 'alice'") as unnamed:
        assign_workspace_owner(store, "study", "bob")
    assert unnamed.value.to_public_detail()["owner"] == "alice"
    with pytest.raises(WorkspaceOwnerChanged, match="belongs to nobody") as unowned:
        assign_workspace_owner(store, "bobwork", "bob", current_owner="alice")
    assert unowned.value.owner is None

    moved = assign_workspace_owner(store, "study", "bob", current_owner="alice")
    assert (moved.previous_owner, moved.owner) == ("alice", "bob")


def test_a_failure_before_the_change_leaves_the_project_as_it_was(store: WorkspaceStore) -> None:
    """The caller sees the previous owner first and can prevent the change."""
    before = _files(store.root)
    seen: list[str | None] = []

    def _refuse(previous: str | None) -> None:
        seen.append(previous)
        raise RuntimeError("not recorded")

    with pytest.raises(RuntimeError, match="not recorded"):
        assign_workspace_owner(store, "study", "alice", before_write=_refuse)

    assert seen == [None]
    assert _files(store.root) == before


@pytest.mark.parametrize("owner", ["", " ", "local", "LOCAL "])
def test_a_word_that_is_no_account_is_refused(store: WorkspaceStore, owner: str) -> None:
    """A project cannot be given to the word for a project without an owner."""
    with pytest.raises(WorkspaceOwnerRefused, match="principal id of an account"):
        assign_workspace_owner(store, "study", owner)


def test_the_project_has_to_be_the_one_that_was_shown(store: WorkspaceStore) -> None:
    """An absent project, another one of the same name and a damaged head are refused."""
    with pytest.raises(KeyError):
        assign_workspace_owner(store, "absent", "alice")
    with pytest.raises(WorkspaceReplaced):
        assign_workspace_owner(
            store, "study", "alice", project_id=store.project_id("bobwork") or "none"
        )
    assert assign_workspace_owner(
        store, "study", "alice", project_id=store.project_id("study")
    ).changed
    (store.workspace_dir("bobwork") / "head.json").write_text("{", encoding="utf-8")
    with pytest.raises(WorkspaceSchemaError, match="not valid JSON"):
        assign_workspace_owner(store, "bobwork", "bob")


def test_the_list_names_the_owner_of_each_project(store: WorkspaceStore) -> None:
    """A project without an owner, or without a readable head, belongs to nobody."""
    assign_workspace_owner(store, "study", "alice")
    (store.workspace_dir("bobwork") / "head.json").unlink()

    owners = workspace_owners(store)

    assert [(entry.name, entry.owner) for entry in owners] == [
        ("bobwork", None),
        ("flat", None),
        ("study", "alice"),
    ]
    assert owners[2].project_id == store.project_id("study")
