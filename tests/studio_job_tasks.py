# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - Studio process-worker test tasks

"""Import-stable tasks used by Studio process-worker tests."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from collections.abc import Mapping

from sc_neurocore.studio.platform.jobs import StudioJobContext

NON_CALLABLE_TASK = 1


def process_echo_task(
    context: StudioJobContext,
    payload: Mapping[str, object],
) -> dict[str, object]:
    """Write one manifest-declared artifact and echo the JSON payload.

    Parameters
    ----------
    context:
        Studio job context that owns the process worker's confined work
        directory.
    payload:
        JSON object loaded by the process-worker entrypoint.

    Returns
    -------
    dict[str, object]
        Path-free payload echo and worker job identifier.
    """
    context.write_artifact("reports/process-result.txt", "process ok")
    return {"payload": dict(payload), "worker_job_id": context.job_id}


def process_sleep_task(
    context: StudioJobContext,
    payload: Mapping[str, object],
) -> dict[str, object]:
    """Sleep for a requested duration to exercise timeout and cancel paths.

    Parameters
    ----------
    context:
        Studio job context supplied by the process worker. The task does not
        need to write artifacts.
    payload:
        JSON object containing an optional numeric ``seconds`` value.

    Returns
    -------
    dict[str, object]
        Path-free completion marker.
    """
    del context
    seconds = payload.get("seconds")
    time.sleep(float(seconds) if isinstance(seconds, int | float) else 1.0)
    return {"slept": True}


def process_failure_task(
    context: StudioJobContext,
    payload: Mapping[str, object],
) -> dict[str, object]:
    """Raise a stable exception for process-worker failure tests.

    Parameters
    ----------
    context:
        Studio job context supplied by the process worker.
    payload:
        JSON object supplied by the process worker.

    Returns
    -------
    dict[str, object]
        This task never returns.

    Raises
    ------
    ValueError
        Always raised with a deterministic message.
    """
    del context, payload
    raise ValueError("hidden local failure detail")


def process_seed_echo_task(
    context: StudioJobContext,
    payload: Mapping[str, object],
) -> dict[str, object]:
    """Read one confined seed input and echo its decoded content.

    Parameters
    ----------
    context:
        Studio job context that exposes the confined seed-input directory.
    payload:
        JSON object with a ``seed_path`` naming the seed input to read.

    Returns
    -------
    dict[str, object]
        Path-free decoded seed content and its byte length.
    """
    seed_path = payload.get("seed_path")
    if not isinstance(seed_path, str) or not seed_path:
        raise ValueError("process seed echo task requires a seed path")
    data = context.read_seed_input(seed_path)
    return {"seed_text": data.decode("utf-8"), "seed_bytes": len(data)}


def _publish_worker_pid(context: StudioJobContext) -> None:
    """Make the readiness marker visible only after the PID is complete.

    Parameters
    ----------
    context:
        Real worker context whose private job directory contains both paths.
    """
    marker = context.recording_output_path("worker.pid")
    pending = context.recording_output_path("worker.pid.pending")
    pending.write_text(str(os.getpid()), encoding="ascii")
    pending.replace(marker)
    context.publish_existing_artifact("worker.pid")


def peer_cancel_process_task(
    context: StudioJobContext, payload: Mapping[str, object]
) -> dict[str, object]:
    """Expose an actual worker PID and remain alive for the cancellation test.

    Parameters
    ----------
    context:
        Confined job context used to signal readiness to the supervisor.
    payload:
        Unused JSON input required by the process task protocol.

    Returns
    -------
    dict[str, object]
        Fallback result if the worker outlives the test intervention.
    """
    _publish_worker_pid(context)
    time.sleep(10.0)
    return {"unexpected_completion": True}


def native_blocking_descendant_task(
    context: StudioJobContext, payload: Mapping[str, object]
) -> dict[str, object]:
    """Hold the worker GIL in native sleep with a TERM-ignoring child in its group.

    Parameters
    ----------
    context:
        Confined job context used to signal readiness to the supervisor.
    payload:
        Unused JSON input required by the process task protocol.

    Returns
    -------
    dict[str, object]
        Fallback result if the worker outlives the test intervention.
    """
    import ctypes

    descendant = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import signal,time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
            "print('ready', flush=True); time.sleep(60)",
        ],
        stdout=subprocess.PIPE,
    )
    assert descendant.stdout is not None
    with descendant.stdout:
        assert descendant.stdout.readline() == b"ready\n"
    context.write_artifact("descendant.pid", str(descendant.pid))
    native_sleep = ctypes.PyDLL(None).sleep
    native_sleep.argtypes = [ctypes.c_uint]
    native_sleep.restype = ctypes.c_uint
    _publish_worker_pid(context)
    native_sleep(30)
    return {}


__all__ = [
    "native_blocking_descendant_task",
    "peer_cancel_process_task",
    "NON_CALLABLE_TASK",
    "process_echo_task",
    "process_failure_task",
    "process_seed_echo_task",
    "process_sleep_task",
]


def task_leaving_descendant(
    context: StudioJobContext, payload: Mapping[str, object]
) -> dict[str, object]:
    """Return a real result while a bounded child still belongs to the worker group.

    Parameters
    ----------
    context : StudioJobContext
        Worker context used to persist the actual group identity.
    payload : Mapping[str, object]
        Unused input required by the task protocol.

    Returns
    -------
    dict[str, object]
        Child PID for independent verification after the supervisor finishes.
    """
    context.write_artifact("group.pid", str(os.getpgrp()))
    child = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(20)"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return {"descendant_pid": child.pid}
