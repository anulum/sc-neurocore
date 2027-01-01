# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — A process that ends while somebody reads about it

"""Start a process that ends at the moment a test names, as the system sees it.

A reader of ``/proc`` can find a process and lose it before it has read its entry. The system
then answers the read with ``ESRCH``. The process here is a real one, and it is killed and waited
for exactly between the two steps of the reader, so the answer is the system's own.
"""

from __future__ import annotations

import subprocess
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

from tests.another_actor import another_actor


@contextmanager
def process_ending_after(at: Callable[..., Any]) -> Iterator[int]:
    """Yield the number of a process that has ended when the next call of ``at`` returns.

    Parameters
    ----------
    at : callable
        The step of the reader after which the process is gone, for example :func:`io.open`.

    Yields
    ------
    int
        The process, which runs until then.
    """
    process = subprocess.Popen(["sleep", "3600"])

    def end() -> None:
        process.kill()
        process.wait()

    try:
        with another_actor(end, at=at, after=True):
            yield process.pid
    finally:
        end()


__all__ = ["process_ending_after"]
