# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Hosted job discovery and execution without the native engine

"""Exercise the actual Studio ASGI application and worker without the engine."""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import os
import signal
import socket
import subprocess
import sys
import sysconfig
import time
import venv
from importlib.metadata import files
from pathlib import Path

import httpx
import pytest
import uvicorn
from coverage import CoverageData
from tools.host_limits import time_limit

PYTHON_ONLY_CONTEXT = "studio-hosted-python-only"


def _python_without_engine(runtime: Path) -> Path:
    """Reuse installed dependencies in an isolated interpreter without the engine wheel."""
    venv.EnvBuilder(symlinks=True).create(runtime)
    python = runtime / "bin/python"
    base_packages = Path(sysconfig.get_path("purelib"))
    packages = runtime / "lib" / base_packages.parent.name / "site-packages"
    coverage_startup = {entry.name for entry in files("coverage") or () if entry.suffix == ".pth"}
    for entry in base_packages.iterdir():
        if entry.name == "sc_neurocore_engine" or entry.name.startswith("sc_neurocore_engine-"):
            continue
        if entry.suffix == ".pth" and entry.name not in coverage_startup:
            continue
        (packages / entry.name).symlink_to(entry)
    return python


def _serve(descriptor: int) -> None:
    """Start the real ASGI application on the inherited loopback listener."""
    assert importlib.util.find_spec("sc_neurocore_engine") is None
    signal.signal(signal.SIGTERM, lambda _signal, _frame: None)
    settings = uvicorn.Config("sc_neurocore.studio.app:create_app", factory=True)
    with socket.socket(fileno=descriptor) as listener:
        uvicorn.Server(settings).run(sockets=[listener])


def _verify_process_coverage(checkout: Path, data_dir: Path, api_pid: int) -> None:
    """Require the engine-absent path and real worker body in distinct raw traces."""
    api_path = "src/sc_neurocore/studio/api/host_jobs.py"
    task_path = "src/sc_neurocore/studio/api/host_job_tasks.py"
    routes = ast.parse((checkout / api_path).read_text())
    describe = next(
        function
        for function in ast.walk(routes)
        if isinstance(function, ast.FunctionDef) and function.name == "describe_host_bridge"
    )
    fallback = next(
        node.body[0].lineno
        for node in ast.walk(describe)
        if isinstance(node, ast.ExceptHandler)
        and isinstance(node.type, ast.Name)
        and node.type.id == "ImportError"
    )
    workers = ast.parse((checkout / task_path).read_text())
    analyse = next(
        function
        for function in workers.body
        if isinstance(function, ast.FunctionDef) and function.name == "run_host_analysis_task"
    )
    publish = next(node.lineno for node in analyse.body if isinstance(node, ast.Return))
    api_traces = []
    worker_traces = []
    for trace in data_dir.glob(".coverage.*"):
        data = CoverageData(basename=str(trace))
        data.read()
        assert data.has_arcs(), trace.name
        assert data.measured_contexts() == {PYTHON_ONLY_CONTEXT}, trace.name
        is_api = f".pid{api_pid}." in trace.name
        if is_api and any(end == fallback for _, end in data.arcs(api_path) or ()):
            api_traces.append(trace.name)
        if not is_api and any(end == publish for _, end in data.arcs(task_path) or ()):
            worker_traces.append(trace.name)
    assert api_traces, "The server did not trace the engine-absent discovery path"
    assert worker_traces, "A separate worker did not trace the analysis publication"
    (data_dir / "process-coverage.txt").write_text(
        f"API traces {api_traces}\nWorker traces {worker_traces}\n", encoding="utf-8"
    )


def test_python_only_host_advertises_and_runs_analysis(tmp_path: Path) -> None:
    """Discover only analysis operations, then execute and download a real result.

    Parameters
    ----------
    tmp_path : Path
        Isolated interpreter, backend storage, server log and coverage directory.
    """
    checkout = Path(__file__).resolve().parents[2]
    python = _python_without_engine(tmp_path / "runtime")
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        origin = f"http://127.0.0.1:{listener.getsockname()[1]}"
        _run_python_only_analysis(checkout, python, tmp_path, listener, origin)


def _run_python_only_analysis(
    checkout: Path, python: Path, tmp_path: Path, listener: socket.socket, origin: str
) -> None:
    """Run the isolated server, assert the result and validate process attribution."""
    environment = os.environ | {
        "COVERAGE_FILE": str(tmp_path / ".coverage"),
        "COVERAGE_RCFILE": str(checkout / "tests" / "studio_host_jobs.coveragerc"),
        "PYTHONNOUSERSITE": "1",
        "PYTHONPATH": os.pathsep.join((str(checkout / "src"), str(checkout))),
        "SC_NEUROCORE_STUDIO_CORS_ORIGINS": origin,
        "SC_NEUROCORE_STUDIO_DEPLOYMENT_PROFILE": "development",
        "SC_NEUROCORE_STUDIO_JOB_ROOT": str(tmp_path / "jobs"),
        "SC_NEUROCORE_STUDIO_WEBSOCKET_ALLOWED_ORIGINS": origin,
        "XDG_CACHE_HOME": str(tmp_path / "cache"),
        "XDG_CONFIG_HOME": str(tmp_path / "config"),
        "XDG_DATA_HOME": str(tmp_path / "data"),
        "XDG_STATE_HOME": str(tmp_path / "state"),
    }
    environment.pop("COVERAGE_PROCESS_START", None)
    environment.pop("COVERAGE_PROCESS_CONFIG", None)
    log_path = tmp_path / "backend.log"
    with (
        log_path.open("wb") as log,
        subprocess.Popen(
            [
                str(python),
                "-B",
                "-m",
                "coverage",
                "run",
                f"--context={PYTHON_ONLY_CONTEXT}",
                __file__,
                str(listener.fileno()),
            ],
            cwd=checkout,
            env=environment,
            stdout=log,
            stderr=subprocess.STDOUT,
            pass_fds=(listener.fileno(),),
        ) as backend,
        httpx.Client(base_url=origin, headers={"Origin": origin}, trust_env=False) as client,
    ):
        listener.close()
        try:
            deadline = time.monotonic() + time_limit(300)
            while True:
                assert backend.poll() is None, log_path.read_text()
                try:
                    described = client.get("/api/studio/host-bridge")
                except (httpx.ConnectError, httpx.ReadTimeout):
                    if time.monotonic() >= deadline:
                        raise
                    time.sleep(0.1)
                else:
                    break
            _exercise_analysis(client, described)
        finally:
            backend.terminate()
            try:
                exit_code = backend.wait(timeout=time_limit(300))
            except subprocess.TimeoutExpired:
                backend.kill()
                backend.wait()
                raise
        assert exit_code == 0, log_path.read_text()
    _verify_process_coverage(checkout, tmp_path, backend.pid)


def _exercise_analysis(client: httpx.Client, described: httpx.Response) -> None:
    """Check operation discovery, scientific values and exact downloaded bytes."""
    assert described.status_code == 200, described.text
    description = described.json()
    assert description["profile"] == "local-first"
    assert description["protocol"] == "sc-neurocore.host-api.v1"
    assert set(description["operations"]) == {
        "simulate",
        "fi_curve",
        "bifurcation",
        "heatmap",
        "sensitivity",
    }
    accepted = client.post(
        "/api/studio/host-jobs",
        json={
            "operation": "simulate",
            "request": {
                "equations": ["dv/dt = I"],
                "current": 2,
                "duration": 1,
                "dt": 0.25,
                "init": {"v": 0},
            },
        },
    )
    assert accepted.status_code == 200, accepted.text
    endpoint = "/api/studio/jobs/" + accepted.json()["job_id"]
    deadline = time.monotonic() + time_limit(300)
    while time.monotonic() < deadline:
        response = client.get(endpoint)
        assert response.status_code == 200, response.text
        job = response.json()
        if job["status"] == "completed":
            break
        assert job["status"] in {"pending", "running"}, job
        time.sleep(0.05)
    else:
        pytest.fail("The Python-only worker did not complete its analysis")
    result = client.get(endpoint + "/artifacts/host/result.json")
    assert result.status_code == 200, result.text
    assert result.json() == job["result"]
    assert result.json()["states"]["v"] == [0.5, 1.0, 1.5, 2.0]
    published = next(
        value for value in job["artifacts"] if value["relative_path"] == "host/result.json"
    )
    assert published["size_bytes"] == len(result.content)
    assert published["sha256"] == hashlib.sha256(result.content).hexdigest()


if __name__ == "__main__":
    _serve(int(sys.argv[1]))
