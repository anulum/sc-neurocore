# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — the memory limit follows the host

"""Compare the limit with what the operating system itself states."""

from __future__ import annotations

import re
import sys
from pathlib import Path

from sc_neurocore._host_memory import host_memory_share


def test_the_share_is_half_of_the_physical_memory_of_this_host() -> None:
    """Linux states its memory; Windows does not state it here, which sets no limit."""
    statement = Path("/proc/meminfo")
    if statement.exists():
        total = re.search(r"^MemTotal:\s+(\d+) kB$", statement.read_text("ascii"), re.MULTILINE)
        assert total is not None
        expected = int(total[1]) * 1024 // 2
    else:
        expected = sys.maxsize
    assert host_memory_share() == expected
