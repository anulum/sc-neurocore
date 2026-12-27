# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — cli studio tests

"""Exercise the Studio commands with real settings, files, processes and servers."""

from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
from pathlib import Path

import pytest

from sc_neurocore.cli.commands.studio import run_studio_deployment_profile
from tests.cli_test_support import run_cli
from tests.studio_reduced_interpreter import reduced_interpreter, run_in_reduced_interpreter
from tools.host_limits import time_limit

ROOT = Path(__file__).resolve().parents[1]

#: A process that has a SIGTERM handler of its own and runs the Studio inside it. A
#: thread asks for the entry page and then sends the signal, as a service manager does.
_HOST = """
import json, os, signal, sys, threading, time, urllib.error, urllib.request
from sc_neurocore.cli import main

port, stop, calls = sys.argv[1], sys.argv[2] == "stop", []

def host_handler(number, frame):
    calls.append(number)

def stop_when_served():
    while True:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health"):
                break
        except urllib.error.HTTPError:
            break
        except OSError:
            time.sleep(0.05)
    os.kill(os.getpid(), signal.SIGTERM)

signal.signal(signal.SIGTERM, host_handler)
if stop:
    threading.Thread(target=stop_when_served, daemon=True).start()
try:
    ended = main(["studio", "--port", port])
except SystemExit as exit_:
    ended = f"exit {exit_.code}"
report = {
    "ended": ended,
    "calls while serving": list(calls),
    "handler is back": signal.getsignal(signal.SIGTERM) is host_handler,
}
os.kill(os.getpid(), signal.SIGTERM)
report["calls afterwards"] = [number == signal.SIGTERM for number in calls]
print("REPORT" + json.dumps(report), flush=True)
"""


def _environment(tmp_path: Path) -> dict[str, str]:
    """Return an environment whose Studio keeps every file below the test's folder."""
    kept = {
        name: value
        for name, value in os.environ.items()
        if not name.startswith("SC_NEUROCORE_STUDIO_")
    }
    return {
        **kept,
        "PYTHONPATH": os.pathsep.join((str(ROOT / "src"), str(ROOT))),
        "BROWSER": "true",
        "SC_NEUROCORE_STUDIO_PROJECT_ROOT": str(tmp_path / "projects"),
        "SC_NEUROCORE_STUDIO_JOB_ROOT": str(tmp_path / "jobs"),
        "SC_NEUROCORE_STUDIO_AUDIT_LOG_PATH": str(tmp_path / "audit.jsonl"),
        "SC_NEUROCORE_STUDIO_BENCHMARK_DATABANK": str(tmp_path / "benchmark.jsonl"),
    }


def _studio_inside_a_host(tmp_path: Path, port: int, end: str) -> tuple[dict[str, object], str]:
    """Run the Studio inside a process with a SIGTERM handler of its own.

    Returns the report of that process and everything that it printed.
    """
    completed = subprocess.run(
        [sys.executable, "-c", _HOST, str(port), end],
        cwd=ROOT,
        env=_environment(tmp_path),
        capture_output=True,
        text=True,
        timeout=time_limit(120),
        check=False,
    )
    printed = completed.stdout
    assert completed.returncode == 0, completed.stderr
    return json.loads(printed.rsplit("REPORT", 1)[1]), printed


def test_the_studio_gives_back_the_sigterm_handler_that_it_found(tmp_path: Path) -> None:
    """The Studio holds the signal only while it serves inside a longer-lived process.

    SIGTERM ends the server and the command returns, without a call of the host's
    handler; the next signal reaches that handler again.
    """
    with socket.socket() as chosen:
        chosen.bind(("127.0.0.1", 0))
        port = chosen.getsockname()[1]
    report, printed = _studio_inside_a_host(tmp_path, port, "stop")
    assert report == {
        "ended": 0,
        "calls while serving": [],
        "handler is back": True,
        "calls afterwards": [True],
    }
    assert "UNPROTECTED local development" in printed
    assert f"http://127.0.0.1:{port}" in printed


def test_a_studio_that_cannot_serve_gives_the_handler_back_as_well(tmp_path: Path) -> None:
    """A taken port ends the server with an exit, and the host's handler is in place again."""
    with socket.socket() as taken:
        taken.bind(("127.0.0.1", 0))
        taken.listen(1)
        report, _ = _studio_inside_a_host(tmp_path, taken.getsockname()[1], "wait")
    assert report.pop("ended") not in (0, "exit 0", "exit None")
    assert report == {
        "calls while serving": [],
        "handler is back": True,
        "calls afterwards": [True],
    }


def test_studio_without_its_extra_names_the_installation(tmp_path: Path) -> None:
    """Where Uvicorn is not installed the command says what to install."""
    python = reduced_interpreter(tmp_path / "python", withheld=["uvicorn"])
    script = """
import contextlib, io, json
from sc_neurocore.cli import main
with contextlib.redirect_stdout(io.StringIO()) as printed:
    status = main(["studio"])
print(json.dumps({"status": status, "printed": printed.getvalue().splitlines()}))
"""
    assert run_in_reduced_interpreter(python, script) == {
        "status": 1,
        "printed": [
            "Error: Studio requires FastAPI + Uvicorn.",
            "Install with: uv pip install sc-neurocore[studio]",
        ],
    }


def test_studio_backup_plan_reports_invalid_configuration(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A setting that the Studio refuses ends the plan with status one and its reason."""
    monkeypatch.setenv("SC_NEUROCORE_STUDIO_DEPLOYMENT_PROFILE", "staging")
    assert run_cli("studio-backup-plan") == 1
    printed = capsys.readouterr().out
    assert printed.startswith("Error: ") and "deployment profile" in printed.lower()


def test_studio_bootstrap_reports_identity_write_failure(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A folder that cannot be made does not leak past the command."""
    (tmp_path / "file").write_text("no folder", encoding="utf-8")
    target = tmp_path / "file" / "identities" / "studio.json"
    assert run_cli("studio-bootstrap-admin", "--identity-file", str(target)) == 1
    printed = capsys.readouterr().out
    assert printed.startswith("Error: ") and "bearer_token" not in printed


def test_studio_deployment_profile_reports_an_unknown_profile(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A caller from Python that names no known profile gets status one and the reason."""
    arguments = argparse.Namespace(studio_profile="cluster", format="json", output=None)
    assert run_studio_deployment_profile(arguments) == 1
    assert "must be local, lab, or server" in capsys.readouterr().out


def test_studio_add_browser_user_reports_store_failure(tmp_path: Path) -> None:
    """An identity file that is none refuses the user, and stays as it was."""
    identities = tmp_path / "identities.json"
    identities.write_text("[]", encoding="utf-8")
    completed = subprocess.run(
        [
            *(sys.executable, "-m", "sc_neurocore.cli", "studio-add-browser-user"),
            *("--identity-file", str(identities), "--username", "operator"),
            *("--role", "studio.viewer", "--password-stdin"),
        ],
        input="correct horse battery staple\n",
        cwd=ROOT,
        env=_environment(tmp_path),
        capture_output=True,
        text=True,
        timeout=time_limit(120),
        check=False,
    )
    assert completed.returncode == 1, completed.stderr
    assert "Error: " in completed.stdout
    assert "correct horse" not in completed.stdout + completed.stderr
    assert identities.read_text(encoding="utf-8") == "[]"
