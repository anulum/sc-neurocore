# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — HTTP behaviour of the Studio installation check

"""Exercise Studio's UI mount and the acceptance client over loopback.

A separate environment in test_studio_distribution starts the installed
launcher. Here Studio's real UI mount serves incomplete builds and a file
server exposes reproducible catalogue responses on the same origin.
"""

from __future__ import annotations

import json
import socket
import subprocess
import sys
import textwrap
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest

from sc_neurocore.neurons.model_registry import MODEL_MODULES
from sc_neurocore.studio.model_catalogue import list_models
from tools import studio_installed_http as client
from tools.host_limits import time_limit
from tools.studio_installed_acceptance import stop_server, wait_until_listening

pytest.importorskip("fastapi")

_NAMES = tuple(MODEL_MODULES)
_SERVER = textwrap.dedent(
    """
    import sys
    from pathlib import Path

    import uvicorn
    from fastapi import FastAPI
    from fastapi.staticfiles import StaticFiles

    from sc_neurocore.studio.api.frontend import mount_studio_frontend
    from sc_neurocore.studio.api.runtime import build_studio_api_context
    from sc_neurocore.studio.api.system import build_system_router
    from sc_neurocore.studio.platform import StudioRuntimeSettings

    app = FastAPI()
    catalogue = Path(sys.argv[3])
    settings = StudioRuntimeSettings(job_root_path=str(catalogue.parent / "jobs"))
    context = build_studio_api_context(app, settings)
    try:
        app.include_router(build_system_router(context))
        mount_studio_frontend(app, app_module_file=sys.argv[1])
        # Serve the exact bytes on disk, including broken documents a registry cannot emit.
        app.mount("/api", StaticFiles(directory=catalogue))
        uvicorn.run(app, host="127.0.0.1", port=int(sys.argv[2]), log_level="warning")
    finally:
        context.studio_job_manager.close()
    """
)


@contextmanager
def serving(root: Path) -> Iterator[str]:
    """Mount the built files and wait for the server that owns them.

    Parameters
    ----------
    root : Path
        Contains the UI and the model catalogue for one test or group of tests.

    Yields
    ------
    str
        Origin of the running HTTP service.
    """
    anchor = root / "one" / "two" / "three" / "four" / "app.py"
    anchor.parent.mkdir(parents=True)
    catalogue = root / "catalogue"
    catalogue.mkdir()
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    origin = f"http://127.0.0.1:{port}"
    server = subprocess.Popen(
        [sys.executable, "-c", _SERVER, str(anchor), str(port), str(catalogue)], text=True
    )
    try:
        wait_until_listening(origin, server, timeout=time_limit(60))
        yield origin
    finally:
        stop_server(server, timeout=time_limit(30))


def build_directory(root: Path) -> Path:
    """Make the frontend build directory that Studio's mount looks for.

    Parameters
    ----------
    root : Path
        Root of the temporary project.

    Returns
    -------
    Path
        Directory for the index and assets.
    """
    dist = root / "studio" / "frontend" / "dist"
    dist.mkdir(parents=True)
    return dist


@pytest.fixture(scope="module")
def running_ui(tmp_path_factory: pytest.TempPathFactory) -> Iterator[tuple[str, Path]]:
    """Start one complete UI for the independent catalogue cases.

    Parameters
    ----------
    tmp_path_factory : pytest.TempPathFactory
        Allocates a private document root for this worker.

    Yields
    ------
    tuple[str, Path]
        Server origin and the path backing its model endpoint.
    """
    root = tmp_path_factory.mktemp("mounted")
    dist = build_directory(root)
    (dist / "assets").mkdir()
    (dist / "assets" / "app.js").write_text("console.log(1)", encoding="utf-8")
    (dist / "index.html").write_text(
        '<script src="/studios/sc-neurocore/assets/app.js"></script>', encoding="utf-8"
    )
    with serving(root) as origin:
        yield origin, root / "catalogue" / "models"


@pytest.fixture
def catalogue(running_ui: tuple[str, Path]) -> Iterator[tuple[str, Path]]:
    """Give each case its own catalogue contents and remove them even on failure.

    Parameters
    ----------
    running_ui : tuple[str, Path]
        Server and path shared by this worker.

    Yields
    ------
    tuple[str, Path]
        An origin and an initially missing file.
    """
    _, path = running_ui
    assert not path.exists()
    try:
        yield running_ui
    finally:
        path.unlink(missing_ok=True)


def test_asset_paths_keeps_the_published_path_once_each_in_order() -> None:
    """Follow each reference to a bundled asset once, in page order."""
    page = (
        '<script src="/studios/sc-neurocore/assets/b.js"></script>'
        '<link href="/studios/sc-neurocore/assets/a.css">'
        '<script src="/studios/sc-neurocore/assets/b.js"></script>'
        '<link href="data:image/svg+xml,x"><script src="/elsewhere/c.js"></script>'
    )
    assert client.asset_paths(page) == [
        "/studios/sc-neurocore/assets/b.js",
        "/studios/sc-neurocore/assets/a.css",
    ]


def test_a_studio_without_an_interface_does_not_redirect(tmp_path: Path) -> None:
    """Refuse a launch without a root redirect.

    Parameters
    ----------
    tmp_path : Path
        Running Studio with a missing build.
    """
    build_directory(tmp_path)
    with (
        serving(tmp_path) as origin,
        pytest.raises(client.AcceptanceFailure, match="the root answered 404 to None"),
    ):
        client.check_served(origin, catalogue=_NAMES)


def test_an_interface_page_naming_no_asset_is_refused(tmp_path: Path) -> None:
    """A page must name at least one asset under the published path.

    Parameters
    ----------
    tmp_path : Path
        Studio serving the page on disk.
    """
    dist = build_directory(tmp_path)
    (dist / "index.html").write_text("<html>no assets</html>", encoding="utf-8")
    with (
        serving(tmp_path) as origin,
        pytest.raises(client.AcceptanceFailure, match="answered 200 and names no asset"),
    ):
        client.check_served(origin, catalogue=_NAMES)


def test_an_asset_the_page_names_but_the_server_lacks_is_refused(tmp_path: Path) -> None:
    """Report the exact asset absent from the installed build.

    Parameters
    ----------
    tmp_path : Path
        Studio serving a page with a missing dependency.
    """
    dist = build_directory(tmp_path)
    (dist / "index.html").write_text(
        '<script src="/studios/sc-neurocore/assets/missing.js"></script>', encoding="utf-8"
    )
    with (
        serving(tmp_path) as origin,
        pytest.raises(
            client.AcceptanceFailure,
            match="asset /studios/sc-neurocore/assets/missing.js answered 404",
        ),
    ):
        client.check_served(origin, catalogue=_NAMES)


def test_a_catalogue_the_server_does_not_list_is_refused(catalogue: tuple[str, Path]) -> None:
    """Reject a working UI when the model catalogue itself is missing.

    Parameters
    ----------
    catalogue : tuple[str, Path]
        Server origin and the missing model file.
    """
    origin, _ = catalogue
    with pytest.raises(
        client.AcceptanceFailure,
        match=f"GET /api/models answered 404, expected {len(_NAMES)} models",
    ):
        client.check_served(origin, catalogue=_NAMES)


@pytest.mark.parametrize(
    ("body", "reason"),
    [
        (b'[{"name":', "invalid JSON"),
        (b'{"name":"LIFNeuron"}', "did not return a list"),
        (b'[{"name":"LIFNeuron"},null]', "no model name at row 2"),
        (b'[{"name":0}]', "no model name at row 1"),
    ],
)
def test_the_catalogue_must_be_a_list_of_named_rows(
    catalogue: tuple[str, Path], body: bytes, reason: str
) -> None:
    """Identify bad HTTP responses before comparing model counts.

    Parameters
    ----------
    catalogue : tuple[str, Path]
        Running server and the file backing the request.
    body : bytes
        Catalogue bytes served by the HTTP process.
    reason : str
        Problem the operator should see.
    """
    origin, path = catalogue
    path.write_bytes(body)
    with pytest.raises(client.AcceptanceFailure, match=f"GET /api/models .*{reason}"):
        client.check_served(origin, catalogue=_NAMES)


def test_a_repeated_model_does_not_replace_a_missing_one(catalogue: tuple[str, Path]) -> None:
    """Reject a duplicate and accept the repaired rows independently of order.

    Parameters
    ----------
    catalogue : tuple[str, Path]
        Running server and its private model file.
    """
    origin, path = catalogue
    rows = list_models()
    path.write_text(json.dumps([rows[0], *rows[:-1]]), encoding="utf-8")
    with pytest.raises(client.AcceptanceFailure, match="catalogue") as caught:
        client.check_served(origin, catalogue=_NAMES)
    assert rows[-1]["name"] in str(caught.value)
    assert rows[0]["name"] in str(caught.value)
    path.write_text(json.dumps(rows[::-1]), encoding="utf-8")
    assert client.check_served(origin, catalogue=_NAMES) == {"assets": 1, "models": len(_NAMES)}


def test_the_failure_names_the_silent_request_and_its_limit() -> None:
    """Hold a TCP connection open without replying to the catalogue request."""
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        url = f"http://127.0.0.1:{listener.getsockname()[1]}/api/models"
        with pytest.raises(client.AcceptanceFailure, match=r"/api/models.*0[.]1 s"):
            client.fetch(
                url,
                timeout=0.1,  # expires: The listener leaves the request unanswered.
            )


def test_an_asset_on_disk_is_not_proof_of_http_delivery(tmp_path: Path) -> None:
    """A readable local file cannot establish that the server delivered it.

    Parameters
    ----------
    tmp_path : Path
        Directory containing an asset outside the running server.
    """
    asset = tmp_path / "app.js"
    asset.write_text("console.log(1)", encoding="utf-8")
    with pytest.raises(client.AcceptanceFailure, match="returned no HTTP status"):
        client.fetch(asset.as_uri())
