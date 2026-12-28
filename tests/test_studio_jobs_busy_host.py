# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio work on a host that is slow to start a worker

"""Start real workers on a slow host, and read what a caller hears when one starts too late."""

from __future__ import annotations

import base64
from collections.abc import Iterator
from contextlib import contextmanager
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from typing import Any

import pytest
from starlette.testclient import TestClient

from sc_neurocore.studio.app import create_app
from sc_neurocore.studio.platform import StudioRuntimeSettings
from sc_neurocore.studio.platform.jobs_worker_refusals import HOST_TOO_BUSY
from sc_neurocore.studio.platform.worker_host import LEAST_START_SECONDS, START_ALLOWANCE_FACTOR
from tests import nir_file_support as files
from tests.studio_worker_guard_support import GuardInterrupter, guard_gone, next_worker

from tools.host_limits import time_limit

REPOSITORY = Path(__file__).resolve().parents[1]
ATTEMPTS = 20
_ALLOWANCE = """
import os, resource, sys, time
from sc_neurocore.studio.platform.worker_host import worker_start_allowance
time.sleep(1.0)
if sys.argv[1] == "new" and os.fork():
    os._exit(os.waitstatus_to_exitcode(os.wait()[1]))
descriptors = resource.getrlimit(resource.RLIMIT_NOFILE)
if sys.argv[1] == "unreadable":
    resource.setrlimit(resource.RLIMIT_NOFILE, (0, descriptors[1]))
allowance = worker_start_allowance()
resource.setrlimit(resource.RLIMIT_NOFILE, descriptors)
print(allowance)
"""


@contextmanager
def _studio(folder: Path) -> Iterator[TestClient]:
    settings = StudioRuntimeSettings(
        job_root_path=str(folder / "jobs"), audit_log_path=str(folder / "audit.jsonl")
    )
    with TestClient(
        create_app(settings),
        base_url="http://127.0.0.1",
        headers={"sec-fetch-site": "none"},
    ) as http:
        yield http


@contextmanager
def _interpreters_that_start_slowly(folder: Path, seconds: float) -> Iterator[Path]:
    """Let every interpreter started meanwhile sleep first, and name it in the file given back."""
    starts = folder / "starts"
    (folder / "sitecustomize.py").write_text(
        "import os, time\n"
        f"time.sleep({seconds})\n"
        f"with open({str(starts)!r}, 'a') as handle:\n"
        "    handle.write(f'{os.getpid()}\\n')\n"
    )
    previous = os.environ.get("PYTHONPATH")
    os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, (str(folder), previous)))
    try:
        yield starts
    finally:
        if previous is None:
            del os.environ["PYTHONPATH"]
        else:
            os.environ["PYTHONPATH"] = previous


def _allowance(case: str) -> tuple[float, float]:
    """Return what a process one second old, or its new child, allows, and how long it lived."""
    path = os.pathsep.join((str(REPOSITORY / "src"), str(REPOSITORY)))
    started = time.monotonic()
    done = subprocess.run(
        [sys.executable, "-c", _ALLOWANCE, case],
        env={**os.environ, "PYTHONPATH": path},
        capture_output=True,
        text=True,
        timeout=time_limit(120.0),
        check=True,
    )
    return float(done.stdout), time.monotonic() - started


def test_the_allowance_grows_with_the_start_of_the_process() -> None:
    """A process that needed a second gives the next one ten times as long, or a little more."""
    allowance, lifetime = _allowance("readable")
    assert allowance >= START_ALLOWANCE_FACTOR * 1.0
    assert allowance <= START_ALLOWANCE_FACTOR * (lifetime + 0.02)


def test_a_process_that_has_just_started_allows_no_less_than_the_least() -> None:
    """Ten times the start of a process that is only just there would be next to nothing."""
    allowance, _ = _allowance("new")
    assert allowance >= LEAST_START_SECONDS


def test_a_process_whose_start_cannot_be_read_allows_the_least() -> None:
    """Without a file descriptor the kernel's record of the start stays closed."""
    allowance, lifetime = _allowance("unreadable")
    assert lifetime > 1.0
    assert allowance == LEAST_START_SECONDS


def test_a_slow_start_does_not_fail_sound_work(tmp_path: Path) -> None:
    """The guard needs more than the least time, as its worker did, and the file is imported."""
    slow = tmp_path / "slow"
    slow.mkdir()
    content = files.write_graph(tmp_path / "graph.nir").read_bytes()
    with _studio(tmp_path) as client:
        with _interpreters_that_start_slowly(slow, LEAST_START_SECONDS + 1.0) as starts:
            answer = client.post(
                "/api/graph/import-nir",
                json={"content_base64": base64.b64encode(content).decode("ascii")},
            )
        assert answer.status_code == 200, answer.text
        assert [item["weight"] for item in answer.json()["graph"]["projections"]] == [0.5]
        assert len(starts.read_text().split()) == 2


@pytest.mark.parametrize("route", ["import", "compile", "archive"])
def test_the_caller_hears_that_the_host_was_too_busy(tmp_path: Path, route: str) -> None:
    """Work whose guard gets no time answers HTTP 503, and the same request succeeds later.

    The guard is stopped while its interpreter starts, which takes long enough to be seen.
    """
    content = files.write_graph(tmp_path / "graph.nir").read_bytes()
    requests: dict[str, tuple[str, dict[str, Any]]] = {
        "import": (
            "/api/graph/import-nir",
            {"content_base64": base64.b64encode(content).decode("ascii")},
        ),
        "compile": ("/api/compile", {"equations": ["dv/dt = I"]}),
        "archive": ("/api/studio/audit/quarantine/archive", {"limit": 1}),
    }
    url, body = requests[route]
    slow = tmp_path / "slow"
    slow.mkdir()
    with _studio(tmp_path) as client, _interpreters_that_start_slowly(slow, 0.3):
        for _ in range(ATTEMPTS):
            interrupter = GuardInterrupter(next_worker(), signal.SIGSTOP)
            interrupter.start()
            answer = client.post(url, json=body)
            interrupter.finish()
            if answer.status_code == 200:
                continue
            (*_, job) = client.get("/api/studio/jobs").json()["jobs"]
            assert (answer.status_code, answer.json()) == (
                503,
                {
                    "detail": {
                        "error": "studio_host_too_busy",
                        "message": HOST_TOO_BUSY,
                        "job_id": job["job_id"],
                    }
                },
            )
            assert (job["status"], job["error"]) == ("failed", HOST_TOO_BUSY)
            assert interrupter.guard is not None and guard_gone(interrupter.guard)
            assert client.post(url, json=body).status_code == 200
            return
        pytest.fail("every guard became ready before it could be stopped")
