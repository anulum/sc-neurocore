# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — supervisor pool shutdown from another Python thread

"""A running supervisor pool stops when another Python thread calls ``force_shutdown``.

``PySpikingControllerPool.start`` held the GIL for the whole control loop, so with no step
limit no other Python thread ran again, and ``force_shutdown`` could never be called. The loop
now runs without the GIL. The case runs in a child interpreter, so a regression shows as a
child that times out rather than a test run that hangs. A forced stop is reported as such:
``start`` raises a ``RuntimeError`` naming ``force_shutdown``, and the safety flag stays clear.

Two callers race on one handle. The rejected start signals when to stop the other,
so this test needs no sleep to guess when the run has begun. The handle is reusable
after the active call reports its forced shutdown.

The pool's error place rises by design, so with the default snapshot period the verifier fails
the run's second or third snapshot within milliseconds, long before the forced stop. The child
therefore offers no snapshot (``snapshot_period=1 << 62``): the forced stop is then the only way
the loop can end, and its report does not depend on which thread wins a race.
"""

from __future__ import annotations

import subprocess
import sys

from tools.host_limits import time_limit

_CHILD = """
import sys
import threading
from sc_neurocore_engine.sc_neurocore_engine import PySpikingControllerPool
pool = PySpikingControllerPool(n_neurons=8, seed=7, snapshot_period=1 << 62)
limit = float(sys.argv[1])
ready = threading.Barrier(2)
finished = threading.Event()
def run():
    ready.wait()
    try:
        print("steps", pool.start(max_steps=0))
    except RuntimeError as error:
        print(str(error))
    finally:
        finished.set()
workers = [threading.Thread(target=run, daemon=True) for _ in range(2)]
for worker in workers:
    worker.start()
rejected = finished.wait(timeout=limit)
pool.force_shutdown()
for worker in workers:
    worker.join(timeout=limit)
assert rejected and not any(worker.is_alive() for worker in workers)
print("tripped" if pool.is_safety_tripped() else "not tripped")
print("restarted", pool.start(max_steps=1))
"""


def test_force_shutdown_from_another_thread_stops_an_unlimited_run() -> None:
    """With no step limit, the main thread still runs and its ``force_shutdown`` ends the loop."""
    limit = time_limit(120)
    result = subprocess.run(
        [sys.executable, "-c", _CHILD, str(limit / 4)],
        capture_output=True,
        text=True,
        timeout=limit,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == [
        "This supervisor pool is already running.",
        "Hardware execution stopped: force_shutdown was called.",
        "not tripped",
        "restarted 1",
    ], result.stdout
