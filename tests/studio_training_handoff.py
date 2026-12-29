# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Training result handoff for the service and monitor tests

"""Let a reader request Stop after real training writes its files but before it returns."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
import sys
from threading import Event

from sc_neurocore.studio.platform.jobs import StudioJobContext, StudioJobManager
from sc_neurocore.studio.platform.training_process import run_training_process_task
from tools.host_limits import time_limit

SHORT_RUN = {"dataset": "synthetic", "batch_size": 1024, "epochs": 1, "timesteps": 1, "hidden": [8]}
_LIMIT = time_limit(300)


@contextmanager
def returning_training(manager: StudioJobManager, owner: str) -> Iterator[str]:
    """Yield the job ID while its worker holds the result, including any real failure."""
    ready, release = Event(), Event()

    def train(context: StudioJobContext) -> dict[str, object]:
        """Wait at the handoff after training has written its files."""
        try:
            return run_training_process_task(context, SHORT_RUN)
        finally:
            ready.set()
            if not release.wait(timeout=_LIMIT):
                raise TimeoutError("The monitor never finished reading the pending stop.")

    job = manager.submit(kind="training", owner=owner, request_id=None, task=train)
    try:
        if not ready.wait(timeout=_LIMIT):
            raise TimeoutError("The training worker did not reach the handoff.")
        yield job.job_id
    finally:
        release.set()
        manager.wait(job.job_id, timeout_seconds=_LIMIT)


def share_training(root: Path, owner: str) -> None:
    """Share the live ledger with the browser's service until the caller closes its pipe."""
    manager = StudioJobManager(
        root=root,
        allowed_kinds=frozenset({"training"}),
        default_timeout_seconds=3 * _LIMIT,
        reconcile=False,
    )
    try:
        with returning_training(manager, owner) as job:
            print(job, flush=True)
            sys.stdin.readline()
    finally:
        manager.close()


if __name__ == "__main__":
    share_training(Path(sys.argv[1]), sys.argv[2])
