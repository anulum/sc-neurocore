# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio CLI startup integration

"""Check HTTP readiness at the real Studio CLI's browser-opener boundary."""

from __future__ import annotations

import json
import os
import shlex
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest

from tools.host_limits import time_limit

ROOT = Path(__file__).resolve().parents[1]
OPENER = '''# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Browser-opener HTTP observation

"""Observe the served URL without opening or automating a GUI."""
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

record = {"url": sys.argv[2]}
try:
    with urllib.request.urlopen(sys.argv[2], timeout=float(sys.argv[3])) as response:
        record.update(status=response.status, body_bytes=len(response.read()))
except (urllib.error.URLError, TimeoutError) as error:
    record.update(error_type=type(error).__name__, error=str(error))
with Path(sys.argv[1]).open("a") as output:
    output.write(json.dumps(record) + "\\n")
'''


@contextmanager
def _launch_studio(
    root: Path,
    port: int,
    overrides: dict[str, str] | None = None,
    *,
    scratch_job_root: bool = False,
) -> Iterator[tuple[subprocess.Popen[str], Path]]:
    opener = root / "opener.py"
    marker = root / "opened.jsonl"
    opener.write_text(OPENER)
    temporary = root / "tmp"
    temporary.mkdir()
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith("SC_NEUROCORE_STUDIO_")
    }
    env.update(
        PYTHONPATH=os.pathsep.join((str(ROOT / "src"), str(ROOT))),
        PYTHONDONTWRITEBYTECODE="1",
        TMPDIR=str(temporary),
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        SC_NEUROCORE_STUDIO_JOB_ROOT=str(root / "jobs"),
        SC_NEUROCORE_STUDIO_AUDIT_LOG_PATH=str(root / "audit.jsonl"),
        SC_NEUROCORE_STUDIO_BENCHMARK_DATABANK=str(root / "benchmark.jsonl"),
        BROWSER=shlex.join((sys.executable, str(opener), str(marker), "%s", str(time_limit(60)))),
    )
    env.update(overrides or {})
    if scratch_job_root:
        # No configured root: the Studio makes a private one in TMPDIR and removes it at exit.
        del env["SC_NEUROCORE_STUDIO_JOB_ROOT"]
    with (root / "cli.log").open("w") as log:
        process = subprocess.Popen(
            [sys.executable, "-m", "sc_neurocore.cli", "studio", "--port", str(port)],
            cwd=ROOT,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            text=True,
        )
        try:
            yield process, marker
        finally:
            if process.poll() is None:
                # Exercise console shutdown; Uvicorn re-raises the received
                # signal after draining. SIGINT unwinds Python and preserves
                # subprocess coverage; SIGTERM has its own test below.
                process.send_signal(signal.SIGINT)
            try:
                process.wait(timeout=time_limit(60))
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=time_limit(60))
                raise AssertionError("Studio did not stop after termination") from None


def _wait_for_opening(process: subprocess.Popen[str], marker: Path) -> None:
    deadline = time.monotonic() + time_limit(120)
    while time.monotonic() < deadline:
        if marker.exists() and marker.read_text().endswith("\n"):
            return
        assert process.poll() is None, (marker.parent / "cli.log").read_text()
        time.sleep(0.05)
    raise AssertionError("The serving Studio did not invoke its browser opener")


def test_studio_opens_a_serving_entry_once(tmp_path: Path) -> None:
    """Open an HTTP-ready entry once across two server notification periods.

    Parameters
    ----------
    tmp_path : Path
        Disposable launcher, opener-observation and runtime storage directory.
    """
    with socket.socket() as selected:
        selected.bind(("127.0.0.1", 0))
        port = selected.getsockname()[1]
    with _launch_studio(tmp_path, port) as (process, marker):
        _wait_for_opening(process, marker)
        opened = json.loads(marker.read_text())
        assert opened["status"] == 200, opened
        assert opened["body_bytes"] > 0
        assert opened["url"].startswith(f"http://127.0.0.1:{port}/")
        with urllib.request.urlopen(opened["url"], timeout=time_limit(60)) as response:
            assert response.status == 200
        time.sleep(32.2)
        assert process.poll() is None
        assert len(marker.read_text().splitlines()) == 1
    assert process.returncode is not None


def test_a_studio_stopped_by_sigterm_returns_cleanly_and_removes_its_scratch_root(
    tmp_path: Path,
) -> None:
    """A service manager's SIGTERM ends the Studio as a clean return, so its exit handlers run.

    With no job root configured the Studio makes a private scratch root in its
    temporary folder and removes it at exit. Uvicorn drains the server on the
    signal, restores the handler it found and raises the signal again; with
    Python's default SIGTERM action that ends the process before any exit
    handler, and the root stays behind.

    Parameters
    ----------
    tmp_path : Path
        Disposable launcher, opener-observation and temporary directory.
    """
    with socket.socket() as selected:
        selected.bind(("127.0.0.1", 0))
        port = selected.getsockname()[1]
    with _launch_studio(tmp_path, port, scratch_job_root=True) as (process, marker):
        _wait_for_opening(process, marker)
        roots = list((tmp_path / "tmp").glob("sc-neurocore-studio-jobs-*"))
        assert len(roots) == 1, roots
        process.send_signal(signal.SIGTERM)
        assert process.wait(timeout=time_limit(60)) == 0, (tmp_path / "cli.log").read_text()
    assert not roots[0].exists()


def test_a_studio_stops_although_a_request_never_ends(tmp_path: Path) -> None:
    """Stop within the grace of the settings while a client holds a request open.

    A live event stream lasts as long as its page is open. The request of this
    test announces a body and never sends the rest of it, so it does not end by
    itself either. Without a grace the Studio waited for it until it was killed,
    and its exit handlers did not run.

    Parameters
    ----------
    tmp_path : Path
        Disposable launcher, opener-observation and temporary directory.
    """
    with socket.socket() as selected:
        selected.bind(("127.0.0.1", 0))
        port = selected.getsockname()[1]
    with _launch_studio(tmp_path, port, scratch_job_root=True) as (process, marker):
        _wait_for_opening(process, marker)
        roots = list((tmp_path / "tmp").glob("sc-neurocore-studio-jobs-*"))
        assert len(roots) == 1, roots
        url = json.loads(marker.read_text())["url"]
        with socket.create_connection(("127.0.0.1", port), timeout=time_limit(60)) as client:
            head = (
                "POST /api/simulate HTTP/1.1",
                f"Host: 127.0.0.1:{port}",
                f"Origin: http://127.0.0.1:{port}",
                "Content-Type: application/json",
                "Content-Length: 100",
            )
            client.sendall("\r\n".join((*head, "", "{")).encode())
            with urllib.request.urlopen(url, timeout=time_limit(60)) as answer:
                assert answer.status == 200
            process.send_signal(signal.SIGTERM)
            assert process.wait(timeout=time_limit(60)) == 0, (tmp_path / "cli.log").read_text()
            assert client.recv(1024).startswith(b"HTTP/1.1 500 ")
    assert not roots[0].exists()


def test_studio_bind_failure_does_not_open_a_browser(tmp_path: Path) -> None:
    """Refuse an occupied port before invoking any browser opener.

    Parameters
    ----------
    tmp_path : Path
        Disposable launcher, opener-observation and runtime storage directory.
    """
    with socket.socket() as occupied:
        occupied.bind(("127.0.0.1", 0))
        occupied.listen(1)
        port = occupied.getsockname()[1]
        with _launch_studio(tmp_path, port) as (process, marker):
            assert process.wait(timeout=time_limit(60)) != 0
            assert not marker.exists()
    assert "address already in use" in (tmp_path / "cli.log").read_text().lower()


@pytest.mark.parametrize(
    ("port", "overrides", "diagnostic"),
    [
        (0, {}, "range 1..65535"),
        (65536, {}, "range 1..65535"),
        (
            8001,
            {"SC_NEUROCORE_STUDIO_CORS_ORIGINS": "http://localhost:8001"},
            "CORS origins must include the selected loopback URL",
        ),
        (
            8001,
            {"SC_NEUROCORE_STUDIO_WEBSOCKET_ALLOWED_ORIGINS": "http://localhost:8001"},
            "WebSocket origins must include the selected loopback URL",
        ),
    ],
)
def test_studio_invalid_launch_settings_do_not_open_a_browser(
    tmp_path: Path, port: int, overrides: dict[str, str], diagnostic: str
) -> None:
    """Refuse invalid ports and mismatched origins before opening any URL.

    Parameters
    ----------
    tmp_path : Path
        Disposable CLI process and observation directory.
    port : int
        Selected CLI port, including both values outside the admitted range.
    overrides : dict[str, str]
        Explicit operator configuration for the refused launch.
    diagnostic : str
        Required caller-visible reason for refusal.
    """
    with _launch_studio(tmp_path, port, overrides) as (process, marker):
        assert process.wait(timeout=time_limit(60)) == 1
        assert not marker.exists()
    assert diagnostic in (tmp_path / "cli.log").read_text()


def test_studio_explicit_origins_with_policies_open_a_serving_entry(tmp_path: Path) -> None:
    """Serve the configured entry with route enforcement and explicit origins.

    Parameters
    ----------
    tmp_path : Path
        Disposable process, runtime storage and HTTP observation directory.
    """
    with socket.socket() as selected:
        selected.bind(("127.0.0.1", 0))
        port = selected.getsockname()[1]
    overrides = {
        "SC_NEUROCORE_STUDIO_CORS_ORIGINS": f"http://127.0.0.1:{port}",
        "SC_NEUROCORE_STUDIO_ENFORCE_ROUTE_POLICIES": "true",
        "SC_NEUROCORE_STUDIO_ALLOW_HEADER_PRINCIPAL": "false",
    }
    with _launch_studio(tmp_path, port, overrides) as (process, marker):
        _wait_for_opening(process, marker)
        opened = json.loads(marker.read_text())
        assert opened["status"] == 200, opened
        assert opened["body_bytes"] > 0
        assert opened["url"].startswith(f"http://127.0.0.1:{port}/")
    assert "UNPROTECTED local development" not in (tmp_path / "cli.log").read_text()
