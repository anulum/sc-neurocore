# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Kernel resource limits for tests that need a real tool to fail

"""Lower a kernel resource limit for a block, so a real tool started inside it fails for real."""

from __future__ import annotations

import resource
from collections.abc import Iterator
from contextlib import contextmanager


#: Bytes that SQLite writes beside a lock of the Studio while it is held. A lower limit refuses
#: the lock before anything else is written.
LOCK_JOURNAL_BYTES = 512


@contextmanager
def file_size_limit(limit: int) -> Iterator[None]:
    """Lower the soft ``RLIMIT_FSIZE`` of this process and its children, then restore it.

    A tool started inside the block inherits the limit, and the kernel stops it
    with ``SIGXFSZ`` when a file it writes would grow past ``limit`` bytes.
    """
    soft, hard = resource.getrlimit(resource.RLIMIT_FSIZE)
    resource.setrlimit(resource.RLIMIT_FSIZE, (limit if hard < 0 else min(limit, hard), hard))
    try:
        yield
    finally:
        resource.setrlimit(resource.RLIMIT_FSIZE, (soft, hard))
