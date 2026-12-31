# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — A desktop start lasts as long as its backend gets on

"""Start real processes, stop and continue them, and see how long a start may take."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import pytest

from sc_neurocore.studio.desktop import DesktopStartRefused
from sc_neurocore.studio.desktop.runtime import DesktopBackend, DesktopInstance
from sc_neurocore.studio.desktop.startup_progress import StartupProgress, process_work
from tests.studio_desktop_owner_support import backend_of, suspended, wait_until
from tests.test_studio_desktop_runtime import _environment, _request
from tools.host_limits import time_limit


@pytest.fixture
def worker() -> Iterator[subprocess.Popen[bytes]]:
    """Run a process that computes until the test ends."""
    process = subprocess.Popen([sys.executable, "-I", "-c", "while True: pass"])
    try:
        yield process
    finally:
        process.kill()
        process.wait(time_limit(60))


def _ticks(pid: int) -> int:
    """Return the processor time of a process that exists."""
    work = process_work(pid)
    assert work is not None
    return work.ticks


def _computes(pid: int) -> None:
    """Wait until a process has used some more processor time."""
    before = _ticks(pid)
    wait_until(lambda: _ticks(pid) > before, "the process computed")


def test_a_process_that_computes_keeps_its_time(worker: subprocess.Popen[bytes]) -> None:
    """Every look finds new work, so the whole time is left again."""
    progress = StartupProgress(worker.pid, 5.0)
    for _ in range(3):
        looked = time.monotonic()
        progress.remaining()
        _computes(worker.pid)
        assert progress.remaining() >= 5.0 - (time.monotonic() - looked)
    assert progress.still_seconds == 5.0
    assert progress.elapsed > 0.0


def test_a_stopped_process_uses_its_time_up(worker: subprocess.Popen[bytes]) -> None:
    """Nothing is done any more, and the log says so."""
    _computes(worker.pid)
    worker.send_signal(signal.SIGSTOP)
    wait_until(lambda: suspended(worker.pid), "the process is stopped")
    progress = StartupProgress(worker.pid, 0.2)
    time.sleep(0.3)
    assert progress.remaining() <= 0.0
    text = progress.describe()
    assert "state T" in text and f"{_ticks(worker.pid)} ticks of processor time" in text
    assert "no progress for 0." in text


def test_the_pause_of_the_watcher_is_not_given_to_the_process(
    worker: subprocess.Popen[bytes],
) -> None:
    """Work between two looks counts from the earlier one, however long ago that was."""
    progress = StartupProgress(worker.pid, 0.2)
    _computes(worker.pid)
    time.sleep(0.3)
    assert progress.remaining() <= 0.0


def test_a_process_that_has_ended_is_named_as_never_seen(
    worker: subprocess.Popen[bytes],
) -> None:
    """There are no counters to compare, and the time runs out."""
    worker.kill()
    worker.wait(time_limit(60))
    assert process_work(worker.pid) is None
    progress = StartupProgress(worker.pid, 0.01)
    time.sleep(0.02)
    assert progress.remaining() <= 0.0
    assert f"process {worker.pid} was never seen" in progress.describe()


def test_a_process_of_another_account_shows_no_bytes() -> None:
    """The system tells the reading only to the owner of a process, and the rest to everybody."""
    first = process_work(1)
    assert first is not None and first.ticks > 0
    assert first.read_bytes == 0 or os.geteuid() == 0


def test_a_start_that_gets_on_slowly_outlasts_its_time(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Hold the real backend again and again, for longer in all than it may stand still.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Fresh desktop profile.
    caplog : pytest.LogCaptureFixture
        What the desktop log receives.
    """
    seconds = time_limit(4)
    backend = DesktopBackend(_environment(tmp_path))
    started: list[DesktopInstance] = []
    owner = threading.Thread(
        target=lambda: started.append(backend.start(timeout_seconds=seconds)), daemon=True
    )
    owner.start()
    try:
        wait_until(lambda: backend_of(os.getpid()) is not None, "the backend was started")
        child = backend_of(os.getpid())
        assert child is not None
        for _ in range(5):
            os.kill(child.pid, signal.SIGSTOP)
            time.sleep(0.3 * seconds)
            assert not started and owner.is_alive()
            os.kill(child.pid, signal.SIGCONT)
            _computes(child.pid)
        owner.join(time_limit(300))
        (instance,) = started
        assert _request(instance.origin, "/api/health") == {"status": "ok"}
    finally:
        backend.cancel_startup()
        owner.join(time_limit(300))
        report = backend.close()
        assert report is not None and report.reaped
    assert "Studio became ready after " in caplog.text


def test_a_backend_that_ends_during_the_start_is_named_with_its_status(tmp_path: Path) -> None:
    """The user learns that the process ended, not that a record is missing.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Fresh desktop profile.
    """
    backend = DesktopBackend(_environment(tmp_path))
    refusals: list[str] = []

    def start() -> None:
        """Keep the refusal of the start."""
        with pytest.raises(DesktopStartRefused) as refusal:
            backend.start(timeout_seconds=time_limit(300))
        refusals.append(str(refusal.value))

    owner = threading.Thread(target=start, daemon=True)
    owner.start()
    wait_until(lambda: backend_of(os.getpid()) is not None, "the backend was started")
    child = backend_of(os.getpid())
    assert child is not None
    os.kill(child.pid, signal.SIGKILL)
    owner.join(time_limit(300))
    assert refusals == [
        "The Studio backend ended with status -9 before it was ready. The backend log tells why."
    ]
    report = backend.close()
    assert report is not None and report.reaped
