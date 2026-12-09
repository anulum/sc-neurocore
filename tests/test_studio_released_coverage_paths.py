# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio files measured by the main coverage reach their rare paths

"""The rare paths of the Studio files that left the coverage omit list.

``studio/network_nir.py``, ``studio/workspace_store.py``, ``studio/workspace_lifecycle.py``,
``studio/api/design.py``, ``studio/api/security.py``, ``studio/platform/identity.py`` and
``studio/platform/bootstrap.py`` are measured by the main coverage union. These tests
reach the refusals, races and error paths the route and store suites do not.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Iterator
from pathlib import Path
import shutil
from typing import Any

import pytest
from starlette.routing import Mount, Route
from starlette.testclient import TestClient

from sc_neurocore.studio.api.security import _iter_leaf_routes, _studio_request_body_limit
from sc_neurocore.studio.app import create_app
from sc_neurocore.studio.platform import identity as identity_module
from sc_neurocore.studio.workspace_store import TRASH_DIR, UNOWNED_OWNER, WorkspaceStore


@pytest.fixture(scope="module")
def client() -> Iterator[TestClient]:
    """Serve the production router in the local profile.

    Yields
    ------
    TestClient
        A client whose requests carry a same-site fetch header.
    """
    with TestClient(
        create_app(), base_url="http://127.0.0.1", headers={"sec-fetch-site": "none"}
    ) as http:
        yield http


@pytest.mark.parametrize(
    ("path", "body", "detail"),
    [
        ("/api/project/a/fork", {}, "new_name required"),
        (
            "/api/project/a/fork",
            {"new_name": "b", "revision": "1"},
            "revision must be an integer revision number",
        ),
        (
            "/api/project/a/branch-refused-edit",
            {"state": {}, "base_revision": 1, "branch_name": 5},
            "branch_name must be a string",
        ),
        ("/api/project/restore", {}, "token required"),
        ("/api/project/import", {"name": "a"}, "name and document required"),
    ],
)
def test_malformed_project_requests_are_refused_before_the_store(
    client: TestClient, path: str, body: dict[str, Any], detail: str
) -> None:
    """Each project route refuses a malformed body with 422 and its reason.

    Parameters
    ----------
    client : TestClient
        The Studio client.
    path : str
        The route.
    body : dict
        The malformed body.
    detail : str
        The expected reason.
    """
    response = client.post(path, json=body)
    assert (response.status_code, response.json()["detail"]) == (422, detail)


def test_route_walk_descends_into_a_mount_of_routes() -> None:
    """A mount that is not a route yields itself and then its own routes."""

    def endpoint(_request: Any) -> None:
        """Answer nothing; the walk never calls it."""

    leaf = Route("/x", endpoint=endpoint)
    mount = Mount("/m", routes=[leaf])
    assert list(_iter_leaf_routes([mount])) == [mount, leaf]


def _run_bounded(messages: list[dict[str, Any]]) -> list[bytes]:
    """Drive the body limit over a scripted receive and return what the app read.

    Parameters
    ----------
    messages : list of dict
        The ASGI messages ``receive`` returns, in order.

    Returns
    -------
    list of bytes
        The bodies the wrapped application received; empty when it never ran.
    """
    seen: list[bytes] = []
    queue = list(messages)

    async def receive() -> dict[str, Any]:
        return queue.pop(0)

    async def send(_message: dict[str, Any]) -> None:
        return None

    async def inner(_scope: Any, inner_receive: Any, _send: Any) -> None:
        seen.append((await inner_receive())["body"])

    bounded = _studio_request_body_limit(inner, max_bytes=16)
    asyncio.run(bounded({"type": "http"}, receive, send))
    return seen


def test_a_disconnect_while_reading_the_body_reaches_no_route() -> None:
    """A client that leaves mid-body is not handed to the application."""
    assert _run_bounded([{"type": "http.disconnect"}]) == []


def test_a_body_in_several_chunks_reaches_the_route_whole() -> None:
    """Chunks are joined until the last one, then replayed once."""
    chunks = [
        {"type": "http.request", "body": b"ab", "more_body": True},
        {"type": "http.request", "body": b"cd", "more_body": False},
    ]
    assert _run_bounded(chunks) == [b"abcd"]


def test_an_identity_store_needs_a_directory_parent(tmp_path: Path) -> None:
    """A parent path that is a file is refused before anything is written."""
    blocker = tmp_path / "not-a-directory"
    blocker.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="parent path must be a directory"):
        identity_module._write_identity_store(
            blocker / "identities.json", service_accounts=(), browser_users=()
        )


def test_a_failed_identity_write_leaves_no_temporary_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The temporary copy is removed and the error raised when the swap fails."""

    def refuse(_self: Path, _target: Path) -> Path:
        raise OSError("swap refused")

    monkeypatch.setattr(Path, "replace", refuse)
    with pytest.raises(OSError, match="swap refused"):
        identity_module._write_identity_store(
            tmp_path / "identities.json", service_accounts=(), browser_users=()
        )
    assert list(tmp_path.iterdir()) == []


def test_a_trash_entry_that_vanishes_before_the_lock_is_not_restored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Restore checks the entry again under the workspace lock."""
    store = WorkspaceStore(root=tmp_path / "workspaces", clock=lambda: 1.0)
    store.save("w", {"note": "kept"})
    token = store.delete("w").name
    real_lock = store.lock

    @contextlib.contextmanager
    def lock_after_removal(name: str) -> Iterator[None]:
        shutil.rmtree(store.root / TRASH_DIR / token)
        with real_lock(name):
            yield

    monkeypatch.setattr(store, "lock", lock_after_removal)
    with pytest.raises(KeyError):
        store.restore(token)


def test_a_workspace_without_a_head_reads_as_unowned_and_without_revisions(
    tmp_path: Path,
) -> None:
    """The held-lock readers answer for a name the store does not hold."""
    store = WorkspaceStore(root=tmp_path / "workspaces", clock=lambda: 1.0)
    assert store._head_owner_held("ghost") == UNOWNED_OWNER
    assert store._revisions_held("ghost") == ()
