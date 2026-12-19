# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Read-only worker termination evidence

"""Prove group termination without signalling an orphan or a reused process ID."""

from __future__ import annotations

import os
import socket
from pathlib import Path
from uuid import UUID


def worker_group_stopped(identity: str, boot_id: str, group_id: int) -> bool:
    """Return true only for a validated old boot or a locally stopped group.

    Only a missing group on this boot proves departure. Even a group with
    only zombies in a process listing can have a new member by the end of
    the scan. Keep its reservation until the kernel reports no such group.
    A signal-zero probe delivers no signal to the group.
    """
    try:
        host, pid, token = identity.split(":", 2)
        if host != socket.gethostname() or int(pid) != group_id or group_id <= 0 or int(token) <= 0:
            return False
        previous_boot = UUID(boot_id)
        current_boot = UUID(Path("/proc/sys/kernel/random/boot_id").read_text().strip())
        if previous_boot != current_boot:
            return True
        try:
            os.killpg(group_id, 0)
        except ProcessLookupError:
            return True
        return False
    except (OSError, ValueError, TypeError, OverflowError):
        return False
