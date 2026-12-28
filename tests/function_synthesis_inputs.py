# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Native synthesis inputs and retained proofs

"""Share verified proofs and control when Yosys and ABC can read their inputs."""

from __future__ import annotations

import os
import subprocess
import sys
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from functools import cache
from pathlib import Path

import pytest

from tools.function_synthesis_aiger import AigerInterface
from tools.function_synthesis_records import SynthesisCase
from tools.function_synthesis_toolchain import SynthesisToolchain
from tools.function_synthesis_yosys import FunctionSynthesisMeasurement
from tools.host_limits import time_limit

NativeProof = tuple[SynthesisCase, Path, SynthesisToolchain]
TimedNativeProof = tuple[NativeProof, float]
GiaCase = tuple[Path, SynthesisToolchain, AigerInterface]
GroupedMeasurement = tuple[SynthesisCase, Path, SynthesisToolchain, FunctionSynthesisMeasurement]
NativePartition = tuple[Path, SynthesisToolchain, int]

# Pytest can collect a file under its basename while another test imports
# that file by package name. Both must use the same key in the worker.
NATIVE_PROOF = pytest.StashKey[TimedNativeProof]()
ARCTAN_PROOF = pytest.StashKey[tuple[NativeProof, FunctionSynthesisMeasurement]]()
GROUPED_MEASUREMENT = pytest.StashKey[GroupedMeasurement]()
NATIVE_PARTITION = pytest.StashKey[NativePartition]()

# Python cannot unregister an audit hook. Keep one observer, with the watched
# log paths confined to the context executing the native command.
_READS: ContextVar[dict[str, tuple[Path, ExitStack, Callable[[Path], None] | None]] | None] = (
    ContextVar("synthesis_reads", default=None)
)


def _observe_log(event: str, args: tuple[object, ...]) -> None:
    """Block input at log creation and restore it before the tool reads its verdict."""
    if event != "open" or (active := _READS.get()) is None or not isinstance(args[0], str):
        return
    request = active.get(args[0])
    if request is None:
        return
    source, cleanup, on_blocked = request
    if args[1] == "x":
        saved = source.with_suffix(source.suffix + ".pending")
        source.rename(saved)
        cleanup.callback(saved.replace, source)
        os.mkfifo(source)
        if on_blocked is not None:
            on_blocked(source)
    else:
        # Retire the request before a retry can open the same log path.
        del active[args[0]]
        cleanup.close()


@cache
def _install_observer() -> None:
    """Attach the observer once, only in workers that exercise native delays."""
    _observe_log.__dict__["__cantrace__"] = True
    sys.addaudithook(_observe_log)


@contextmanager
def withhold_native_inputs(
    requests: dict[Path, Path], *, on_blocked: Callable[[Path], None] | None = None
) -> Iterator[None]:
    """Delay selected reads by the real tools, then restore their original inputs.

    Parameters
    ----------
    requests : dict[Path, Path]
        Each native log and the input its command reads. The files belong
        to the test's private working directory. A FIFO with no writer
        blocks the reader until GNU timeout terminates it.
    on_blocked : Callable[[Path], None] | None, default=None
        Called with the pipe path before the native tool opens it. A test can
        use this handshake to distinguish a process signal from a timeout.

    Yields
    ------
    None
        The acquisition runs with the original commands and their real limits.
    """
    _install_observer()
    with ExitStack() as cleanup:
        active = {
            str(log): (source, cleanup.enter_context(ExitStack()), on_blocked)
            for log, source in requests.items()
        }
        token = _READS.set(active)
        cleanup.callback(_READS.reset, token)
        yield


def stop_synthesis_worker(worker: subprocess.Popen[bytes] | subprocess.Popen[str]) -> None:
    """Reap a cache reader or writer, allowing it to release native resources first.

    Parameters
    ----------
    worker : subprocess.Popen[bytes] | subprocess.Popen[str]
        The cache process started by this test. A completed worker needs no signal.
    """
    if worker.poll() is not None:
        return
    worker.terminate()
    try:
        worker.wait(timeout=time_limit(5))
    except subprocess.TimeoutExpired:
        worker.kill()
        worker.wait(timeout=time_limit(5))
