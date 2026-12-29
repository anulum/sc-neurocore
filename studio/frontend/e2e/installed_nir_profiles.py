# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Installed Studio NIR acceptance

"""Qualify complete and incomplete Studio profiles through the installed CLI."""

from __future__ import annotations

import argparse
import base64
from collections.abc import Callable, Iterator
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import runpy
import socket
import subprocess
import sys
import time
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from sc_neurocore.studio.network_graph import create_population, graph_to_envelope

REMEDY = 'NIR support is unavailable. Install it with pip install "sc-neurocore[studio]".'
CAPABILITY = "/api/studio/capabilities/studio.nir"
EXPORT = "/api/graph/export-nir"
IMPORT = "/api/graph/import-nir"
COMPILE = "/api/nir/compile?module_name=installed_nir_check"
JOBS = "/api/studio/jobs"

# Read the host policy without exposing the source tree to the installed interpreter.
time_limit: Callable[[float], float] = runpy.run_path(
    str(Path(__file__).resolve().parents[3] / "tools" / "host_limits.py")
)["time_limit"]

WITHOUT_NIR = """
import sys

class WithoutNIR:
    def find_spec(self, name, path=None, target=None):
        if name == "nir":
            raise ModuleNotFoundError("No module named 'nir'", name="nir")
        return None

sys.meta_path.insert(0, WithoutNIR())
from sc_neurocore.cli import main
sys.argv = ["sc-neurocore", "studio", "--port", sys.argv[1]]
raise SystemExit(main())
"""


def http(origin: str, route: str, payload: dict[str, Any] | bytes | None = None) -> tuple[int, Any]:
    """Call the installed Studio over loopback with JSON or raw HDF5."""
    headers = {"Sec-Fetch-Site": "none"}
    data: bytes | None = None
    if isinstance(payload, dict):
        headers["Content-Type"] = "application/json"
        data = json.dumps(payload).encode()
    elif isinstance(payload, bytes):
        headers["Content-Type"] = "application/octet-stream"
        data = payload
    request = Request(origin + route, data, headers)
    try:
        with urlopen(request, timeout=time_limit(120)) as response:
            return int(response.status), json.load(response)
    except HTTPError as error:
        with error:
            return error.code, json.load(error)


def wait_until_ready(process: subprocess.Popen[bytes], origin: str, log: Path) -> None:
    """Wait for the actual server's health response or expose its startup failure."""
    deadline = time.monotonic() + time_limit(300)
    while process.poll() is None and time.monotonic() < deadline:
        try:
            if http(origin, "/api/health") == (200, {"status": "ok"}):
                return
        except (OSError, URLError):
            pass
        time.sleep(0.2)
    raise RuntimeError(f"Installed Studio did not become ready. {log.read_text()[-4000:]}")


@contextmanager
def studio(root: Path, python: Path, *, emulate_absence: bool = False) -> Iterator[str]:
    """Serve a new loopback Studio with isolated jobs, projects and audit state."""
    root.mkdir()
    with socket.socket() as reservation:
        reservation.bind(("127.0.0.1", 0))
        port = reservation.getsockname()[1]
    command = [str(python), "-I", "-B"]
    if emulate_absence:
        command.extend(["-c", WITHOUT_NIR, str(port)])
    else:
        command.extend([str(python.with_name("sc-neurocore")), "studio", "--port", str(port)])
    env = {
        **os.environ,
        "BROWSER": "true",
        "OPENBLAS_NUM_THREADS": "1",
        "SC_NEUROCORE_STUDIO_JOB_ROOT": str(root / "jobs"),
        "SC_NEUROCORE_STUDIO_PROJECT_ROOT": str(root / "projects"),
        "SC_NEUROCORE_STUDIO_AUDIT_LOG_PATH": str(root / "audit.jsonl"),
    }
    log = root / "startup.log"
    origin = f"http://127.0.0.1:{port}"
    with log.open("wb") as console:
        process = subprocess.Popen(command, cwd=root, env=env, stdout=console, stderr=console)
        try:
            wait_until_ready(process, origin, log)
            yield origin
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=time_limit(120))
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=time_limit(120))
    with socket.socket() as probe:
        probe.settimeout(time_limit(120))
        assert probe.connect_ex(("127.0.0.1", port)) != 0


def roundtrip(origin: str, graph: dict[str, Any]) -> tuple[str, bytes]:
    """Export, reimport and compile the same HDF5 bytes from the installed API."""
    status, capability = http(origin, CAPABILITY)
    assert status == 200 and capability["healthy"], capability
    status, exported = http(origin, EXPORT, graph)
    assert status == 200, exported
    encoded: str = exported["content_base64"]
    raw = base64.b64decode(encoded, validate=True)
    assert raw.startswith(b"\x89HDF\r\n\x1a\n")
    status, imported = http(origin, IMPORT, {"content_base64": encoded})
    assert status == 200 and imported["origin"] == "studio", imported
    assert imported["graph"]["populations"][0]["id"] == graph["populations"][0]["id"]
    status, compiled = http(origin, COMPILE, raw)
    assert status == 200 and compiled["module_name"] == "installed_nir_check", compiled
    assert "module installed_nir_check" in compiled["top_module"]
    assert compiled["total_neurons"] == graph["populations"][0]["count"]
    return encoded, raw


def check_incomplete(
    origin: str,
    graph: dict[str, Any],
    encoded: str,
    raw: bytes,
) -> None:
    """Require the same refusal before admission and preserve non-NIR graph operations."""
    status, capability = http(origin, CAPABILITY)
    assert status == 200 and not capability["healthy"] and capability["status"] == "unavailable"
    assert capability["requirements"] == [{"name": "nir", "available": False, "detail": REMEDY}]
    assert http(origin, "/api/studio/capabilities/studio.network_canvas")[1]["healthy"]
    before = http(origin, JOBS)
    assert before[0] == 200, before
    expected = (422, {"detail": {"code": "nir_dependency_unavailable", "reason": REMEDY}})
    assert http(origin, EXPORT, graph) == expected
    assert http(origin, IMPORT, {"content_base64": encoded}) == expected
    assert http(origin, COMPILE, raw) == expected
    status, imported = http(origin, IMPORT, graph_to_envelope(graph))
    assert status == 200 and imported["origin"] == "studio-envelope", imported
    assert http(origin, JOBS) == before
    assert http(origin, "/api/health") == (200, {"status": "ok"})


def main() -> None:
    """Run both installed profiles, optionally using a real NIR-free environment."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--without-python", type=Path)
    args = parser.parse_args()
    directory: Path = args.directory.resolve()
    directory.mkdir(parents=True)
    python = Path(sys.executable)
    population = create_population(count=2, drive={"kind": "constant", "current": 2.0})
    population["id"] = "installed_lif"
    graph = {"populations": [population], "projections": []}
    with studio(directory / "complete", python) as origin:
        encoded, raw = roundtrip(origin, graph)
    negative_python: Path | None = args.without_python
    if negative_python is not None:
        subprocess.run(
            [
                str(negative_python),
                "-I",
                "-c",
                "from importlib.util import find_spec; assert find_spec('nir') is None",
            ],
            check=True,
            timeout=time_limit(300),
        )
    incomplete = directory / "incomplete"
    with studio(
        incomplete, negative_python or python, emulate_absence=negative_python is None
    ) as origin:
        check_incomplete(origin, graph, encoded, raw)
    assert REMEDY in (incomplete / "startup.log").read_text()
    print(
        json.dumps(
            {
                "complete": [200, 200, 200],
                "incomplete": [422, 422, 422],
                "physical_absence": negative_python is not None,
                "job_ledger_unchanged": True,
                "hdf5_sha256": hashlib.sha256(raw).hexdigest(),
            }
        )
    )


if __name__ == "__main__":
    main()
