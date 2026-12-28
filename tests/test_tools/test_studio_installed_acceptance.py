# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — The installed-Studio acceptance refuses what a user could not use

"""Each refusal of the release acceptance, against real processes and servers.

The accepted path runs in ``tests/test_studio_distribution.py`` on a built wheel.
These cases use real environments, the release CLI and child processes. The HTTP
checks on incomplete builds and catalogue responses live in test_studio_installed_http.
"""

from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import sys
import sysconfig
from pathlib import Path

import pytest

from tools import studio_installed_acceptance as tool
from tools.host_limits import time_limit


_REPO = Path(__file__).resolve().parents[2]


def _free_port() -> int:
    """Find a free port on the test host.

    Returns
    -------
    int
        Ephemeral port on the loopback interface.
    """
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


def _environment(root: Path, *paths: Path) -> Path:
    """Create an environment whose search path gains exactly the given paths.

    Parameters
    ----------
    root : Path
        Directory for the environment.
    *paths : Path
        Import roots to add.

    Returns
    -------
    Path
        Interpreter of the new environment.
    """
    subprocess.run(
        [sys.executable, "-m", "venv", "--without-pip", str(root)],
        check=True,
        timeout=time_limit(120),
    )
    python = root / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    purelib = subprocess.run(
        [str(python), "-c", "import sysconfig; print(sysconfig.get_path('purelib'))"],
        capture_output=True,
        text=True,
        check=True,
        timeout=time_limit(60),
    ).stdout.strip()
    (Path(purelib) / "acceptance.pth").write_text(
        "".join(f"{path}\n" for path in paths), encoding="utf-8"
    )
    return python


def test_an_environment_without_the_package_is_refused(tmp_path: Path) -> None:
    """A caller's PYTHONPATH does not lend the installation a package.

    Parameters
    ----------
    tmp_path : Path
        Location for an empty virtual environment.
    """
    python = _environment(tmp_path / "empty")
    with pytest.raises(tool.AcceptanceFailure, match="sc_neurocore does not import"):
        tool.locate_installation(str(python), checkout=_REPO)
    assert tool.main(["--python", str(python), "--port", str(_free_port())]) == 1
    trace = []
    if os.environ.get("STUDIO_ACCEPTANCE_TRACE_CLI") == "1":
        trace = ["-m", "coverage", "run", "--rcfile=tests/studio_installed_acceptance.coveragerc"]
    result = subprocess.run(
        [
            sys.executable,
            *trace,
            "tools/studio_installed_acceptance.py",
            "--python",
            str(python),
            "--port",
            str(_free_port()),
        ],
        cwd=_REPO,
        env={**os.environ, "PYTHONPATH": str(_REPO / "src")},
        text=True,
        capture_output=True,
        check=False,
        timeout=time_limit(120),
    )
    assert result.returncode == 1, result.stderr
    report = json.loads(result.stdout)
    assert report["accepted"] is False
    assert "sc_neurocore does not import" in report["reason"]


def test_an_environment_importing_the_checkout_is_refused(tmp_path: Path) -> None:
    """Identify a caller that launches Studio from the source tree.

    Parameters
    ----------
    tmp_path : Path
        Directory for the environment with the checkout on its search path.
    """
    python = _environment(tmp_path / "checkout", _REPO / "src", Path(sysconfig.get_path("purelib")))
    with pytest.raises(tool.AcceptanceFailure, match="imports from the checkout"):
        tool.locate_installation(str(python), checkout=_REPO)


def test_a_server_that_exits_before_listening_is_refused() -> None:
    """Name the launcher's exit status without waiting for a dead process."""
    server = subprocess.Popen([sys.executable, "-c", "raise SystemExit(3)"], text=True)
    with pytest.raises(tool.AcceptanceFailure, match="exited with status 3 before listening"):
        tool.wait_until_listening(
            f"http://127.0.0.1:{_free_port()}", server, timeout=time_limit(60)
        )


def test_a_server_that_never_answers_is_refused() -> None:
    """Bound the wait for a process that stays alive without listening."""
    server = subprocess.Popen(
        [sys.executable, "-c", "import sys; sys.stdin.read()"], stdin=subprocess.PIPE, text=True
    )
    try:
        with pytest.raises(tool.AcceptanceFailure, match="did not answer within 1 s"):
            tool.wait_until_listening(
                f"http://127.0.0.1:{_free_port()}",
                server,
                timeout=1,  # expires: The live process never opens a port.
            )
    finally:
        tool.stop_server(server, timeout=time_limit(30))
        assert server.stdin is not None
        server.stdin.close()


def test_a_server_whose_health_route_fails_is_refused(tmp_path: Path) -> None:
    """Stop serving the health file once the HTTP process is ready.

    Parameters
    ----------
    tmp_path : Path
        Document root for the live server.
    """
    health = tmp_path / "api" / "health"
    health.parent.mkdir()
    health.write_text("ready", encoding="utf-8")
    port = _free_port()
    server = subprocess.Popen(
        [sys.executable, "-m", "http.server", str(port), "--bind", "127.0.0.1"],
        cwd=tmp_path,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        text=True,
    )
    try:
        origin = f"http://127.0.0.1:{port}"
        tool.wait_until_listening(origin, server, timeout=time_limit(60))
        health.unlink()
        with pytest.raises(tool.AcceptanceFailure, match="did not answer within 3 s"):
            tool.wait_until_listening(
                origin,
                server,
                timeout=3,  # expires: The health file has been removed from the live server.
            )
        assert tool.fetch(f"{origin}/api/health").status == 404
    finally:
        tool.stop_server(server, timeout=time_limit(30))


def test_the_report_names_an_interpreter_that_cannot_start(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Report an absent interpreter as a failed acceptance.

    Parameters
    ----------
    tmp_path : Path
        Empty directory where the interpreter is expected.
    capsys : pytest.CaptureFixture[str]
        Output the caller would parse.
    """
    missing = str(tmp_path / "missing-python")
    assert tool.main(["--python", missing, "--port", str(_free_port())]) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["accepted"] is False
    assert missing in report["reason"]


def test_an_import_that_exhausts_its_budget_is_reported() -> None:
    """Stop an actual import with no time left to read the result."""
    with pytest.raises(tool.AcceptanceFailure, match="did not import sc_neurocore within 0 s"):
        tool.locate_installation(
            sys.executable,
            checkout=_REPO,
            timeout=0,  # expires: The interpreter has no time to import.
        )


def test_an_existing_server_cannot_answer_for_the_installation() -> None:
    """Refuse a busy port before a reply from another process can count."""
    with socket.create_server(("127.0.0.1", 0)) as existing:
        port = existing.getsockname()[1]
        with pytest.raises(tool.AcceptanceFailure, match=f"cannot reserve http://127.0.0.1:{port}"):
            tool.accept(sys.executable, checkout=_REPO, port=port)
        with socket.create_connection(("127.0.0.1", port), timeout=time_limit(2)):
            pass


def test_a_port_outside_the_launcher_range_is_refused() -> None:
    """The acceptance and the launcher must agree on the port range."""
    with pytest.raises(tool.AcceptanceFailure, match="Studio port must be in the range"):
        tool.accept(sys.executable, checkout=_REPO, port=65536)


def test_shutdown_reaps_a_server_that_ignores_termination(tmp_path: Path) -> None:
    """A health endpoint must stop listening even if its process ignores SIGTERM.

    Parameters
    ----------
    tmp_path : Path
        The HTTP process serves the readiness file from this directory.
    """
    health = tmp_path / "api" / "health"
    health.parent.mkdir()
    health.write_text("ready", encoding="utf-8")
    port = _free_port()
    server = subprocess.Popen(
        [
            sys.executable,
            "-c",
            """
import signal
import sys
from http.server import HTTPServer, SimpleHTTPRequestHandler
signal.signal(signal.SIGTERM, signal.SIG_IGN)
HTTPServer(("127.0.0.1", int(sys.argv[1])), SimpleHTTPRequestHandler).serve_forever()
""",
            str(port),
        ],
        cwd=tmp_path,
        text=True,
    )
    try:
        origin = f"http://127.0.0.1:{port}"
        tool.wait_until_listening(origin, server, timeout=time_limit(60))
        tool.stop_server(server, timeout=time_limit(1))
        assert server.returncode is not None
        if os.name == "posix":
            assert server.returncode == -signal.SIGKILL
        with pytest.raises(ConnectionRefusedError):
            socket.create_connection(("127.0.0.1", port), timeout=time_limit(2))
    finally:
        if server.poll() is None:
            server.kill()
            server.wait(timeout=time_limit(30))
