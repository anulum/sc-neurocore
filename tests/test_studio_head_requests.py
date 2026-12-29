# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — HTTP methods declared by local and hosted Studio services
"""Exercise method selection across the router and the running Studio service."""

from __future__ import annotations

import socket
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import httpx2
import uvicorn
from fastapi import FastAPI
from starlette.responses import FileResponse

from sc_neurocore.studio.app import create_app
from sc_neurocore.studio.platform.settings import StudioRuntimeSettings
from tools.host_limits import time_limit


def _studio(root: Path, *, enforce: bool) -> FastAPI:
    """Create a Studio whose persistent state belongs to this test."""
    return create_app(
        StudioRuntimeSettings(
            enforce_route_policies=enforce,
            job_root_path=str(root / "jobs"),
            audit_log_path=str(root / "audit.jsonl"),
        )
    )


@contextmanager
def _serve(app: FastAPI) -> Iterator[httpx2.Client]:
    """Keep the loopback socket bound from allocation until server shutdown."""
    with socket.create_server(("127.0.0.1", 0)) as listener:
        port = listener.getsockname()[1]
        server = uvicorn.Server(uvicorn.Config(app, log_level="error"))
        thread = threading.Thread(target=server.run, kwargs={"sockets": [listener]})
        thread.start()
        try:
            with httpx2.Client(
                base_url=f"http://127.0.0.1:{port}", timeout=time_limit(60), trust_env=False
            ) as client:
                yield client
        finally:
            server.should_exit = True
            thread.join(timeout=time_limit(60))
            assert not thread.is_alive(), "Studio did not finish shutting down"


def test_head_on_a_public_get_route_is_refused(tmp_path: Path) -> None:
    """The route answers GET, and HEAD without a policy is unclassified."""
    with _serve(_studio(tmp_path, enforce=True)) as client:
        assert client.get("/api/models/query").status_code == 200
        assert client.head("/api/models/query").status_code == 403


def test_head_does_not_reach_a_protected_route(tmp_path: Path) -> None:
    """A caller without an identity gets neither GET nor HEAD of a protected route."""
    with _serve(_studio(tmp_path, enforce=True)) as client:
        assert client.get("/api/studio/jobs").status_code == 401
        assert client.head("/api/studio/jobs").status_code == 403


def test_head_never_runs_the_get_route(tmp_path: Path) -> None:
    """The code of a GET route does not run for a refused HEAD request."""
    app = _studio(tmp_path, enforce=True)
    served: list[str] = []

    @app.get("/api/counted")
    def counted() -> dict[str, int]:
        """Record that the route ran."""
        served.append("ran")
        return {"served": len(served)}

    with _serve(app) as client:
        assert client.head("/api/counted").status_code == 403
        assert served == []


def test_local_head_never_counts_as_a_download(tmp_path: Path) -> None:
    """A header request leaves the first download to the first GET."""
    app = _studio(tmp_path, enforce=False)
    report = tmp_path / "events.csv"
    report.write_bytes(b"epoch,events\n1,375\n")
    downloads: list[str] = []

    @app.get("/reports/events")
    def download() -> FileResponse:
        """Serve the report with the number of downloads including this one."""
        downloads.append(report.name)
        return FileResponse(report, headers={"X-Downloads": str(len(downloads))})

    with _serve(app) as client:
        response = client.head("/reports/events")
        assert (response.status_code, downloads) == (405, [])
        assert response.headers["allow"] == "GET"
        assert response.content == b""
        first = client.get("/reports/events")
        assert first.status_code == 200
        assert first.headers["x-downloads"] == "1"
        assert first.content == report.read_bytes()


def test_local_head_uses_an_explicit_handler_after_get(tmp_path: Path) -> None:
    """An additional HEAD operation on a Studio path takes precedence over GET."""
    app = _studio(tmp_path, enforce=False)
    catalogue = tmp_path / "catalogue.txt"
    catalogue.write_bytes(app.title.encode("utf-8"))

    @app.head("/api/models/query")
    def catalogue_headers() -> FileResponse:
        """Return the catalogue file metadata without serving a query result."""
        return FileResponse(catalogue)

    with _serve(app) as client:
        response = client.head("/api/models/query")
        assert response.status_code == 200
        assert response.content == b""
        assert int(response.headers["content-length"]) == catalogue.stat().st_size
        assert "last-modified" in response.headers
        query = client.get("/api/models/query")
        assert query.status_code == 200
        assert query.content != catalogue.read_bytes()


def test_local_head_obeys_the_studio_route_contract(tmp_path: Path) -> None:
    """Included routers also require an explicit HEAD, even for a stream."""
    with _serve(_studio(tmp_path, enforce=False)) as client:
        assert client.get("/api/training/jobs").status_code == 200
        assert client.head("/api/training/jobs").status_code == 405
        stream = client.head("/api/training/stream/sj_0000000000000000")
        assert stream.status_code == 405
        assert stream.headers["allow"] == "GET"
        assert client.head("/api/no-such-operation").status_code == 404
