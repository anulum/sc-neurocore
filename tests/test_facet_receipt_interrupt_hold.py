# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Interrupt during the validator's start
"""An interrupt that lands while the validator starts is held until the process is owned.

``subprocess.Popen`` starts the child before it returns. An interrupt raised in
between left the recorder without the process it must stop, and the validator
ran on. A profile function of the interpreter watches these tests: when the part
of ``Popen`` that starts the child returns, it sends a real SIGINT to this
process. The capture has to stop and reap the child.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
from types import FrameType
from typing import Any

import pytest

from tests.interrupt_support import python_interrupts
import tools.facet_receipt_evidence as evidence
from tools.host_limits import time_limit

pytestmark = pytest.mark.skipif(os.name != "posix", reason="POSIX signals and process groups")

_SLEEPER = [sys.executable, "-c", "import time; time.sleep(3600)"]


@contextmanager
def _interrupt_at_the_end_of_the_start() -> Iterator[list[int]]:
    """Interrupt this process once, when ``Popen`` has started its child or failed to.

    Yields
    ------
    list of int
        Receives the id of the child, also of one that could not run its program.
    """
    started: list[int] = []

    def watch(frame: FrameType, event: str, _value: Any) -> None:
        code = frame.f_code
        if (
            event == "return"
            and code.co_name == "_execute_child"
            and code.co_filename == subprocess.__file__
        ):
            sys.setprofile(None)
            started.append(frame.f_locals["self"].pid)
            os.kill(os.getpid(), signal.SIGINT)

    with python_interrupts():
        sys.setprofile(watch)
        try:
            yield started
        finally:
            sys.setprofile(None)


def _capture(command: list[str], folder: Path) -> evidence.CapturedExecution:
    """Capture a command in a folder with the environment of the tests."""
    return evidence.capture_execution(
        command, repo_root=folder, environment=dict(os.environ), timeout=time_limit(60)
    )


def _require_reaped(started: list[int]) -> None:
    """Require that one child was started and that nothing of it is left, a zombie included."""
    assert len(started) == 1
    with pytest.raises(ProcessLookupError):
        os.kill(started[0], 0)


def test_an_interrupt_during_the_start_stops_and_reaps_the_child(tmp_path: Path) -> None:
    """The held interrupt is raised once the child is owned, and cleanup reaps it."""
    with _interrupt_at_the_end_of_the_start() as started:
        try:
            captured = _capture(_SLEEPER, tmp_path)
        except KeyboardInterrupt:
            os.kill(started[0], signal.SIGKILL)
            pytest.fail("The interrupt was raised inside the start, and the child ran on.")
        assert signal.getsignal(signal.SIGINT) is signal.default_int_handler
    assert isinstance(captured.interruption, KeyboardInterrupt)
    assert captured.exit_code == -signal.SIGKILL
    _require_reaped(started)


class _InterruptingEnvironment(Mapping[str, str]):
    """The environment of this process, which interrupts it when the start reads the entries."""

    def __getitem__(self, name: str) -> str:
        """Return one variable of this process."""
        return os.environ[name]

    def __len__(self) -> int:
        """Return how many variables there are."""
        return len(os.environ)

    def __iter__(self) -> Iterator[str]:
        """Send the interrupt, then name the variables."""
        os.kill(os.getpid(), signal.SIGINT)
        return iter(os.environ)


def test_an_interrupt_before_the_child_exists_is_held_as_well(tmp_path: Path) -> None:
    """The interrupt lands in the middle of the start; the child is started, stopped and reaped.

    The interpreter measures nothing while a profile function runs, and so not what the recorder
    does with the interrupt in the other cases.
    """
    with python_interrupts():
        captured = evidence.capture_execution(
            _SLEEPER,
            repo_root=tmp_path,
            environment=_InterruptingEnvironment(),
            timeout=time_limit(60),
        )
        assert signal.getsignal(signal.SIGINT) is signal.default_int_handler
    assert isinstance(captured.interruption, KeyboardInterrupt)
    assert captured.exit_code == -signal.SIGKILL


def test_an_interrupt_during_a_failed_start_reaches_the_caller(tmp_path: Path) -> None:
    """A start that fails after an interrupt gives the interrupt, not the start error."""
    with _interrupt_at_the_end_of_the_start() as started:
        with pytest.raises(KeyboardInterrupt):
            _capture([str(tmp_path / "no-such-program")], tmp_path)
        assert signal.getsignal(signal.SIGINT) is signal.default_int_handler
    _require_reaped(started)


@pytest.mark.parametrize(
    ("command", "refusal"),
    [
        (["./no-such-program"], evidence.ExecutionStartError),
        ([sys.executable, "-c", "a line with \0 inside"], ValueError),
    ],
    ids=["no such program", "an argument that no program can get"],
)
def test_a_failed_start_without_an_interrupt_names_its_reason(
    tmp_path: Path, command: list[str], refusal: type[Exception]
) -> None:
    """A missing program is a start error, another failure stays what it is; both restore the handler."""
    with python_interrupts():
        with pytest.raises(refusal):
            _capture(command, tmp_path)
        assert signal.getsignal(signal.SIGINT) is signal.default_int_handler


def test_a_clean_run_restores_the_handler_and_holds_nothing(tmp_path: Path) -> None:
    """Without an interrupt the child runs to its end and SIGINT is the caller's again."""
    with python_interrupts():
        captured = _capture([sys.executable, "-c", "pass"], tmp_path)
        assert signal.getsignal(signal.SIGINT) is signal.default_int_handler
    assert captured.exit_code == 0 and captured.interruption is None


def test_an_ignored_sigint_is_left_alone(tmp_path: Path) -> None:
    """A caller that ignores SIGINT keeps ignoring it; nothing is held or installed."""
    with python_interrupts():
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        captured = _capture([sys.executable, "-c", "pass"], tmp_path)
        assert signal.getsignal(signal.SIGINT) is signal.SIG_IGN
    assert captured.exit_code == 0


def test_a_worker_thread_starts_the_child_without_touching_sigint(tmp_path: Path) -> None:
    """Off the main thread no handler may be installed, and none is."""
    before = signal.getsignal(signal.SIGINT)
    results: list[evidence.CapturedExecution] = []
    worker = threading.Thread(
        target=lambda: results.append(_capture([sys.executable, "-c", "pass"], tmp_path))
    )
    worker.start()
    worker.join(timeout=time_limit(120))
    assert len(results) == 1 and results[0].exit_code == 0
    assert signal.getsignal(signal.SIGINT) is before
