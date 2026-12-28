# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Parent-owned worker registration handshake

"""Gate managed task import on committed registration, without worker database access."""

from __future__ import annotations

import os
import logging
import select
import subprocess
import threading
import time
from typing import TYPE_CHECKING

from sc_neurocore.studio.platform.jobs_ledger_connections import DEFAULT_BUSY_TIMEOUT_MS
from sc_neurocore.studio.platform.jobs_ledger_supervisor import supervisor_identity
from sc_neurocore.studio.platform.worker_host import WorkerStartLate

if TYPE_CHECKING:
    from sc_neurocore.studio.platform.jobs_ledger import StudioJobLedger

_LOG = logging.getLogger(__name__)

#: How long the registration may first wait for the writer lock of the ledger, in seconds.
_LEDGER_WAIT_SECONDS = DEFAULT_BUSY_TIMEOUT_MS / 1000

#: How long a worker waits at least for its parent's grant, in seconds. The parent writes
#: ``ready`` only after its registration commits, and that commit may first wait up to the
#: ledger's busy timeout for the writer lock; the margin covers the commit itself and
#: scheduling. A host that was slow to start the worker gets a longer margin. A shorter wait
#: would turn a slow but successful registration into a failed job. A refusing or dead parent
#: closes the channel, and that EOF still ends the wait at once.
REGISTRATION_GRANT_SECONDS = _LEDGER_WAIT_SECONDS + 5.0


def start_worker_registration(
    ledger: StudioJobLedger,
    job_id: str,
    process: subprocess.Popen[bytes],
    expected_supervisor: str,
) -> threading.Thread:
    """Capture the owned child before polling, then commit asynchronously and grant once.

    The supervisor continues timeout/cancellation monitoring while SQLite may
    wait for its writer lock. EOF is refusal. Identity arguments are observations
    of the trusted parent, not an interface for untrusted network assertions.
    """
    stream = process.stdin
    if stream is None:
        raise ValueError("Managed worker needs a private registration pipe.")
    # Observation never raises: unreadable metadata yields start token 0,
    # which registration refuses.
    identity = supervisor_identity(process.pid)

    def register() -> None:
        from sc_neurocore.studio.platform.jobs_worker_custody import register_worker

        try:
            with stream:
                register_worker(ledger, job_id, expected_supervisor, identity, process.pid)
                stream.write(b"ready\n")
                stream.flush()
        except Exception as exc:
            # A missing grant fails closed in the worker. The supervisor owns
            # result/error observation and group reaping, including late EOF.
            _LOG.warning("Studio worker registration refused: %s", type(exc).__name__)
        finally:
            ledger.close()

    try:
        thread = threading.Thread(target=register, daemon=True, name=f"studio-register-{job_id}")
        thread.start()
    except BaseException:
        stream.close()
        raise
    return thread


def await_worker_registration(descriptor: int, *, allowance: float = 0.0) -> None:
    """Require the exact parent grant in the time that the host gets for it.

    EOF, a malformed token or trailing bytes refuse at once; silence refuses at the deadline.

    Parameters
    ----------
    descriptor : int
        Readable end of the channel on which the parent grants.
    allowance : float, default=0.0
        How long this host may take for a step of the start, as
        :func:`~sc_neurocore.studio.platform.worker_host.worker_start_allowance` measured it
        before the wait. It comes on top of the wait for the ledger. The whole wait never
        lasts less than :data:`REGISTRATION_GRANT_SECONDS`.

    Raises
    ------
    WorkerStartLate
        The parent said nothing in that time.
    RuntimeError
        The channel ended without the grant or carried something else.
    """
    expected = b"ready\n"
    received = b""
    deadline = time.monotonic() + max(REGISTRATION_GRANT_SECONDS, _LEDGER_WAIT_SECONDS + allowance)
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0 or not select.select([descriptor], [], [], remaining)[0]:
            raise WorkerStartLate("Worker registration timed out.")
        part = os.read(descriptor, len(expected) + 1 - len(received))
        if not part and received == expected:
            return
        received += part
        if not part or not expected.startswith(received):
            raise RuntimeError("Worker registration was not confirmed.")
