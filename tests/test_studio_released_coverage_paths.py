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

import contextlib
import json
import shutil
import socket
import sys
import threading
import time
from collections.abc import Callable, Iterator
from http.client import HTTPConnection
from pathlib import Path
from types import FrameType
from typing import Any

import pytest
import uvicorn
from starlette.responses import JSONResponse
from starlette.routing import Mount, Route
from starlette.testclient import TestClient

from sc_neurocore.studio.app import create_app
from sc_neurocore.studio.platform import StudioRuntimeSettings
from sc_neurocore.studio.platform import identity as identity_module
from sc_neurocore.studio.platform.identity import add_studio_browser_user_record
from sc_neurocore.studio.workspace_store import TRASH_DIR, UNOWNED_OWNER, WorkspaceStore
from tests.studio_identity_support import _write_identity_file
from tools.host_limits import time_limit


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


def test_a_mount_before_them_does_not_hide_the_routes_of_studio() -> None:
    """An operator's mounted routes are looked through, and a project route keeps its rule."""
    app = create_app()
    app.router.routes.insert(0, Mount("/own", routes=[Route("/page", endpoint=JSONResponse)]))
    with TestClient(app, base_url="http://127.0.0.1", headers={"sec-fetch-site": "none"}) as client:
        refused = client.post(
            "/api/project/a/fork", content="new_name=b", headers={"content-type": "text/plain"}
        )
    assert (refused.status_code, refused.json()) == (415, {"detail": "json_content_type_required"})


@pytest.fixture(scope="module")
def server(tmp_path_factory: pytest.TempPathFactory) -> Iterator[uvicorn.Server]:
    """Serve Studio on a socket of this host, for clients that send a body in parts."""
    settings = StudioRuntimeSettings(job_root_path=str(tmp_path_factory.mktemp("jobs")))
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        running = uvicorn.Server(
            uvicorn.Config(create_app(settings), port=listener.getsockname()[1], log_level="error")
        )
        worker = threading.Thread(target=running.run, kwargs={"sockets": [listener]}, daemon=True)
        worker.start()
        _wait_until(lambda: running.started or not worker.is_alive())
        assert running.started
        yield running
        running.should_exit = True
        worker.join(time_limit(60))
        assert not worker.is_alive()


def _wait_until(reached: Callable[[], bool]) -> None:
    """Wait for a state of the server, which nothing here can hurry."""
    deadline = time.monotonic() + time_limit(60)
    while not reached():
        assert time.monotonic() < deadline
        time.sleep(0.01)


def test_a_disconnect_while_reading_the_body_reaches_no_route(server: uvicorn.Server) -> None:
    """A client that leaves mid-body gets no answer, and the server goes on."""
    head = (
        "POST /api/project/a/fork HTTP/1.1",
        f"Host: 127.0.0.1:{server.config.port}",
        "Sec-Fetch-Site: none",
        "Content-Type: application/json",
        "Content-Length: 100",
    )
    with socket.create_connection(("127.0.0.1", server.config.port)) as leaving:
        leaving.sendall("\r\n".join((*head, "", '{"new_name"')).encode("ascii"))
        _wait_until(lambda: len(server.server_state.tasks) == 1)
        leaving.shutdown(socket.SHUT_WR)
        assert leaving.recv(1024) == b""
    _wait_until(lambda: not server.server_state.tasks)
    assert _fork(server, [b"{}"]) == (422, {"detail": "new_name required"})


def test_a_body_in_several_chunks_reaches_the_route_whole(server: uvicorn.Server) -> None:
    """The route reads one JSON object out of chunks that hold none."""
    chunks = [b'{"new_na', b'me": "b", "revi', b'sion": "1"}']
    detail = "revision must be an integer revision number"
    assert _fork(server, chunks) == (422, {"detail": detail})


def _fork(server: uvicorn.Server, chunks: list[bytes]) -> tuple[int, Any]:
    """Send the chunks to the fork route and return its status and its answer."""
    connection = HTTPConnection("127.0.0.1", server.config.port, timeout=time_limit(60))
    with contextlib.closing(connection):
        headers = {"sec-fetch-site": "none", "content-type": "application/json"}
        connection.request("POST", "/api/project/a/fork", body=iter(chunks), headers=headers)
        response = connection.getresponse()
        return response.status, json.loads(response.read())


def test_an_identity_store_needs_a_directory_parent(tmp_path: Path) -> None:
    """A parent path that is a file is refused before anything is written."""
    blocker = tmp_path / "not-a-directory"
    blocker.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="parent path must be a directory"):
        identity_module._write_identity_store(
            blocker / "identities.json", service_accounts=(), browser_users=()
        )


def test_a_failed_identity_write_leaves_no_temporary_file(tmp_path: Path) -> None:
    """Somebody puts a directory in the place of the store while a new user is written."""
    store = tmp_path / "identities.json"
    _write_identity_file(store, "words of an administrator")

    def observe(frame: FrameType, event: str, _argument: object) -> None:
        """Change the place when the finished copy gets its permissions, before the swap."""
        if event == "call" and frame.f_code is Path.chmod.__code__ and store.is_file():
            store.unlink()
            store.mkdir()

    previous = sys.getprofile()
    sys.setprofile(observe)
    try:
        with pytest.raises(OSError) as refused:
            add_studio_browser_user_record(
                store,
                username="new",
                principal_id="new",
                roles=["studio.viewer"],
                password="words of a new user",
            )
    finally:
        sys.setprofile(previous)
    assert Path(refused.value.filename2) == store
    assert store.is_dir() and not list(store.iterdir())
    assert not list(tmp_path.glob("*.tmp")) and not list(tmp_path.glob(".*.tmp"))


def test_a_trash_entry_that_vanishes_before_the_lock_is_not_restored(tmp_path: Path) -> None:
    """Restore looks for the entry again when it has the workspace that another one held."""
    store = WorkspaceStore(root=tmp_path / "workspaces", clock=lambda: 1.0)
    store.save("w", {"note": "kept"})
    token = store.delete("w").name
    waiting = threading.Event()
    refusals: list[str] = []

    def observe(frame: FrameType, event: str, _argument: object) -> None:
        """Say when the restoring thread asks for the workspace."""
        if event == "call" and frame.f_code is WorkspaceStore.lock.__code__:
            waiting.set()

    def restore() -> None:
        """Restore the entry, which the first look still finds."""
        sys.setprofile(observe)
        try:
            store.restore(token)
        except KeyError as error:
            refusals.append(str(error.args[0]))

    restoring = threading.Thread(target=restore)
    with store.lock("w"):
        restoring.start()
        assert waiting.wait(time_limit(60))
        shutil.rmtree(store.root / TRASH_DIR / token)
    restoring.join(time_limit(60))
    assert refusals == [token]


def test_a_workspace_without_a_head_reads_as_unowned_and_without_revisions(
    tmp_path: Path,
) -> None:
    """The held-lock readers answer for a name the store does not hold."""
    store = WorkspaceStore(root=tmp_path / "workspaces", clock=lambda: 1.0)
    assert store._head_owner_held("ghost") == UNOWNED_OWNER
    assert store._revisions_held("ghost") == ()
