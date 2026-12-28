# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Kernel observations at an actual graph worker loop barrier

"""Stop a real graph worker inside its numerical loop without replacing execution."""

from __future__ import annotations

import json
import os
import resource
import signal
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

import pytest

from sc_neurocore.studio.graph_job import GRAPH_REQUEST_SEED
from tools.host_limits import time_limit


@dataclass(frozen=True)
class GraphWorkerProbe:
    """Test-owned startup instrumentation and its actual worker observation."""

    directory: Path
    marker: Path

    def stopped_pid(self, job_snapshot: Callable[[], str]) -> int:
        """Wait for a real loop observation and confirm the process is kernel-stopped.

        Parameters
        ----------
        job_snapshot : Callable[[], str]
            Read the public job record if the observer misses its deadline.

        Returns
        -------
        int
            The PID of the stopped worker whose start time matches the observation.
        """
        deadline = time.monotonic() + time_limit(30)
        while not self.marker.exists():
            if time.monotonic() >= deadline:
                pytest.fail(f"Graph worker never reached its loop barrier. Job: {job_snapshot()}")
            time.sleep(0.01)
        record = json.loads(self.marker.read_text())
        assert record["task"] == "run_graph_job" and record["step"] == 1
        pid = int(record["pid"])
        while "\nState:\tT" not in Path(f"/proc/{pid}/status").read_text():
            if time.monotonic() >= deadline:
                pytest.fail(f"Graph worker did not stop at its barrier. Job: {job_snapshot()}")
            time.sleep(0.01)
        assert Path(f"/proc/{pid}/stat").read_text().split()[21] == record["start_ticks"]
        return pid

    def assert_limits(
        self, expected: dict[int, tuple[int, int]], job_snapshot: Callable[[], str]
    ) -> None:
        """Check the actual stopped graph worker's kernel limits.

        Parameters
        ----------
        expected : dict[int, tuple[int, int]]
            Expected soft and hard limits keyed by resource.
        job_snapshot : Callable[[], str]
            Read the public job record if the observer misses its deadline.
        """
        pid = self.stopped_pid(job_snapshot)
        for kind, limits in expected.items():
            assert resource.prlimit(pid, kind) == limits


@pytest.fixture
def graph_worker_probe(
    request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[GraphWorkerProbe | None]:
    """Install opt-in independent Python monitoring for the real graph worker only."""
    if not getattr(request, "param", False):
        yield None
        return
    directory = tmp_path / "graph-worker-observer"
    directory.mkdir()
    marker = directory / "loop.json"
    code = f"""import json, os, signal, sys
from pathlib import Path

marker = Path({str(marker)!r})
armed = False

def in_graph_job(frame):
    '''Identify the graph task in the real Python stack.'''
    while frame is not None:
        code = frame.f_code
        if code.co_name == "run_graph_job" and code.co_filename.endswith("/sc_neurocore/studio/graph_job.py"):
            return True
        frame = frame.f_back
    return False

def observe(frame, event, argument):
    '''Record and stop the graph worker at the start of its second step.'''
    if event != "call":
        return
    loop = frame.f_back
    if loop is None or loop.f_code.co_name != "_run_python" or not loop.f_code.co_filename.endswith("/sc_neurocore/network/network.py"):
        return
    if loop.f_locals.get("step") != 1:
        return
    if not in_graph_job(loop):
        return
    sys.setprofile(None)
    pending = marker.with_suffix(".pending")
    pending.write_text(json.dumps({{
        "pid": os.getpid(),
        "start_ticks": Path("/proc/self/stat").read_text().split()[21],
        "task": "run_graph_job",
        "step": loop.f_locals["step"],
    }}))
    pending.replace(marker)
    os.kill(os.getpid(), signal.SIGSTOP)

def arm_at_seed_read(event, args):
    '''Enable the profiler inside the graph task as it opens its seed.'''
    global armed
    if armed or event != "open":
        return
    path = args[0]
    if not isinstance(path, (str, bytes)) or os.path.basename(os.fsdecode(path)) != {GRAPH_REQUEST_SEED!r}:
        return
    if in_graph_job(sys._getframe(1)):
        assert sys.getprofile() is None, "A graph worker already has a profile observer"
        armed = True
        sys.setprofile(observe)

# Workers open their real request seed after interpreter startup and registration.
sys.addaudithook(arm_at_seed_read)
"""
    header = "\n".join(Path(__file__).read_text().splitlines()[:7]) + "\n"
    (directory / "sitecustomize.py").write_text(header + code)
    monkeypatch.setenv("PYTHONPATH", str(directory) + os.pathsep + os.environ.get("PYTHONPATH", ""))
    try:
        yield GraphWorkerProbe(directory, marker)
    finally:
        if marker.exists():
            observed = json.loads(marker.read_text())
            pid = int(observed["pid"])
            try:
                stat = Path(f"/proc/{pid}/stat").read_text().split()
                if stat[21] == observed["start_ticks"] and stat[2] == "T":
                    os.kill(pid, signal.SIGCONT)
            except (FileNotFoundError, ProcessLookupError):
                pass
