# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — the memory that one task may take on this host

"""Derive a memory limit from the host that carries the work, not from a fixed figure."""

from __future__ import annotations

import os
import sys


def host_memory_share() -> int:
    """Return the memory that one task may take here: half of the physical memory.

    Returns
    -------
    int
        A size in bytes, or ``sys.maxsize`` on a platform that does not state its memory.
    """
    if "SC_PHYS_PAGES" not in getattr(os, "sysconf_names", {}):
        return sys.maxsize
    return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") // 2
