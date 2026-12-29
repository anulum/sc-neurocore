# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Python's interrupt handler for the length of a test
"""Let a test send itself an interrupt wherever the run was started.

A shell that starts a program in the background lets it ignore SIGINT, and
every program below inherits that. An interrupt then does nothing, so a test
that waits for ``KeyboardInterrupt`` fails although nothing is wrong.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
import signal


@contextmanager
def python_interrupts() -> Iterator[None]:
    """Give SIGINT the handler that raises ``KeyboardInterrupt``, then the former one again.

    Yields
    ------
    None
        While the handler is Python's own.
    """
    previous = signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, previous)
