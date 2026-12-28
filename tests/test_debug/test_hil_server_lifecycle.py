# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests for the life of the HIL debugger service

"""Build, start and stop the real HIL debugger service in real installations.

One installation has the Go package of the service, as a checkout does. The other one has
only an installed binary beside its interpreter. Each case runs in a child process and asks
the service over its port.
"""

from __future__ import annotations

import os
import shutil
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from tests.studio_linked_installation import linked_installation, run_in_installation
from tests.studio_reduced_interpreter import reduced_interpreter

SERVICE = "accel/go/services/hil_debugger"
GO_FILES = tuple(f"{SERVICE}/{name}" for name in ("access.go", "main.go", "go.mod", "go.sum"))

#: What every child starts with: a free port, a request to the service and the captured messages.
_PRELUDE = """
import contextlib, http.client, io, json, os, pathlib, socket, sys
from sc_neurocore.debug.hil_debugger import HILDebugger
from sc_neurocore.debug.hil_server import HILServerDaemon

def free_port():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]

def ask(port, path="/health", **headers):
    connection = http.client.HTTPConnection("127.0.0.1", port)
    try:
        connection.request("GET", path, headers={k.replace("_", "-"): v for k, v in headers.items()})
        return connection.getresponse().status
    finally:
        connection.close()

said = io.StringIO()
def quietly(call, **options):
    with contextlib.redirect_stdout(said):
        return call(**options)

port = free_port()
"""


def _run(
    source: Path,
    script: str,
    *arguments: str,
    interpreter: Path | None = None,
    environment: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Run ``script`` after the prelude, without access settings of this process.

    Parameters
    ----------
    source : Path
        The installation of the child.
    script : str
        Python source that prints one JSON object last.
    *arguments : str
        Passed to the script.
    interpreter : Path | None, default=None
        The interpreter of the child, by default the running one.
    environment : Mapping[str, str] | None, default=None
        Further variables of the child.

    Returns
    -------
    dict[str, Any]
        What the script printed.
    """
    access = {"HIL_HOST": "", "HIL_TOKEN": "", "HIL_ALLOWED_ORIGINS": ""}
    return run_in_installation(
        source,
        _PRELUDE + script,
        *arguments,
        interpreter=interpreter,
        environment={**access, **(environment or {})},
    )


@pytest.fixture(scope="module")
def checkout(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Return an installation with the Go package, in which the service was built once."""
    if shutil.which("go") is None and os.environ.get("SC_NEUROCORE_REQUIRE_GO") != "1":
        pytest.skip("the Go toolchain is not installed")
    source = linked_installation(tmp_path_factory.mktemp("checkout"), real_files=GO_FILES)
    answer = _run(
        source,
        """
debugger = HILDebugger(port=port)
before = debugger.is_running
started = quietly(debugger.start)
running, health = debugger.is_running, ask(port)
again = quietly(debugger.start)
debugger.stop(); debugger.stop()
print(json.dumps({"states": [before, started, running, again, debugger.is_running],
    "health": health, "url": debugger.url == f"http://localhost:{port}",
    "said": said.getvalue()}))
""",
    )
    assert answer["states"] == [False, True, True, True, False], answer["said"]
    assert answer["health"] == 200
    assert answer["url"] is True
    assert answer["said"].count("Compiling") == 1
    return source


@pytest.fixture(scope="module")
def binary(checkout: Path) -> Path:
    """Return the service that the checkout has built."""
    return checkout / "sc_neurocore" / SERVICE / "hil_debugger"


def test_an_installed_service_starts_without_the_go_package(tmp_path: Path, binary: Path) -> None:
    """The service beside the interpreter starts as it is, on a host that has no Go."""
    source = linked_installation(tmp_path / "package", real_files=(), withheld=(SERVICE,))
    python = reduced_interpreter(tmp_path / "environment", withheld=())
    shutil.copy(binary, python.parent)
    answer = _run(
        source,
        """
daemon = HILServerDaemon(port=port)
started = quietly(daemon.start)
health = ask(port)
daemon.stop()
print(json.dumps({"started": started, "health": health, "said": said.getvalue()}))
""",
        interpreter=python,
        environment={"PATH": str(tmp_path)},
    )
    assert answer["started"] is True, answer["said"]
    assert answer["health"] == 200
    assert "Compiling" not in answer["said"]


def test_without_a_service_and_its_package_the_build_command_is_named(tmp_path: Path) -> None:
    """An installation with neither of the two is refused when the daemon is made."""
    source = linked_installation(tmp_path / "package", real_files=(), withheld=(SERVICE,))
    python = reduced_interpreter(tmp_path / "environment", withheld=())
    answer = _run(
        source,
        """
try:
    HILServerDaemon(port=port)
except FileNotFoundError as error:
    print(json.dumps({"reason": str(error)}))
""",
        interpreter=python,
    )
    assert answer["reason"].startswith("HIL Debugger Go binary not found.")
    assert "go build -o hil_debugger ." in answer["reason"]


@pytest.mark.parametrize(
    ("damaged", "path", "build", "reason"),
    [
        (True, None, True, "Build failed: "),
        (False, "", True, "Build failed, cannot run go: "),
        (False, None, False, "hil_debugger not found."),
    ],
    ids=["source with an error", "no Go", "not built"],
)
def test_a_service_that_cannot_be_made_is_not_started(
    tmp_path: Path, damaged: bool, path: str | None, build: bool, reason: str
) -> None:
    """A failed build, an absent Go and an absent binary each give False and a message."""
    if damaged and shutil.which("go") is None:
        pytest.skip("the Go toolchain is not installed")
    source = linked_installation(tmp_path / "package", real_files=GO_FILES)
    if damaged:
        with (source / "sc_neurocore" / SERVICE / "main.go").open("a", encoding="utf-8") as text:
            text.write("\nfunc broken( {\n")
    answer = _run(
        source,
        """
daemon = HILServerDaemon(port=port)
started = quietly(daemon.start, build=sys.argv[1] == "True")
print(json.dumps({"states": [started, daemon.is_running], "said": said.getvalue()}))
""",
        str(build),
        environment=None if path is None else {"PATH": path},
    )
    assert answer["states"] == [False, False]
    assert reason in answer["said"]


def test_a_second_service_on_a_port_is_refused(checkout: Path, binary: Path) -> None:
    """The first service keeps its port, and the second daemon does not take it for its own."""
    assert binary.is_file()
    answer = _run(
        checkout,
        """
first, second = HILServerDaemon(port=port), HILServerDaemon(port=port)
started = [quietly(first.start, build=False), quietly(second.start, build=False)]
states = [first.is_running, second.is_running]
health = ask(port)
second.stop(); first.stop()
print(json.dumps({"started": started, "states": states, "health": health,
    "port": port, "said": said.getvalue()}))
""",
    )
    assert answer["started"] == answer["states"] == [True, False]
    assert answer["health"] == 200
    assert f"Port {answer['port']} of 127.0.0.1 already has a server." in answer["said"]


def test_a_service_that_ends_at_once_gives_its_reason(checkout: Path, binary: Path) -> None:
    """The service refuses to leave the loopback address without a token, and the daemon says so."""
    assert binary.is_file()
    answer = _run(
        checkout,
        """
daemon = HILServerDaemon(port=port, host="0.0.0.0")
started = quietly(daemon.start, build=False)
print(json.dumps({"states": [started, daemon.is_running], "said": said.getvalue()}))
""",
    )
    assert answer["states"] == [False, False]
    assert "Server crashed: " in answer["said"]
    assert "HIL_HOST is not a loopback address; set HIL_TOKEN" in answer["said"]


def test_a_service_that_is_not_ready_in_time_is_stopped(checkout: Path, binary: Path) -> None:
    """Without any time to answer, the started service is ended and its port is free again."""
    assert binary.is_file()
    answer = _run(
        checkout,
        """
daemon = HILServerDaemon(port=port, ready_timeout=0.0)  # expires: the case itself
started = quietly(daemon.start, build=False)
try:
    ask(port)
except ConnectionRefusedError:
    free = True
print(json.dumps({"states": [started, daemon.is_running], "free": free, "said": said.getvalue()}))
""",
    )
    assert answer["states"] == [False, False]
    assert answer["free"] is True
    assert "Timeout waiting for readiness." in answer["said"]


@pytest.mark.skipif(sys.platform != "linux", reason="finds the service through /proc")
def test_a_service_that_does_not_end_by_itself_is_killed(checkout: Path, binary: Path) -> None:
    """A service that the system has halted cannot react to the request to end."""
    assert binary.is_file()
    answer = _run(
        checkout,
        """
import signal, threading
daemon = HILServerDaemon(port=port)
started = quietly(daemon.start, build=False)
children = pathlib.Path(f"/proc/self/task/{threading.get_native_id()}/children").read_text()
service, = map(int, children.split())
os.kill(service, signal.SIGSTOP)
quietly(daemon.stop)
print(json.dumps({"states": [started, daemon.is_running],
    "left": pathlib.Path(f"/proc/{service}").exists()}))
""",
    )
    assert answer["states"] == [True, False]
    assert answer["left"] is False


def test_the_service_answers_however_much_it_prints(checkout: Path, binary: Path) -> None:
    """The service prints a line for each refused request, more than a pipe can hold."""
    assert binary.is_file()
    answer = _run(
        checkout,
        """
daemon = HILServerDaemon(port=port)
started = quietly(daemon.start, build=False)
answers = [ask(port, "/ws", Connection="Upgrade", Upgrade="websocket", Sec_WebSocket_Version="13",
    Sec_WebSocket_Key="x" * 24, Origin="http://elsewhere.invalid") for _ in range(1500)]
health = ask(port)
daemon.stop()
print(json.dumps({"started": started, "answers": sorted(set(answers)), "health": health}))
""",
    )
    assert answer == {"started": True, "answers": [403], "health": 200}
