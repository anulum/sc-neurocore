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
    return worker_group_hold_reason(identity, boot_id, group_id) is None


def worker_group_hold_reason(identity: str, boot_id: str, group_id: int) -> str | None:
    """Return a path-free obstacle to proving departure, or None on proof.

    Validate persisted fields before accepting even an earlier boot. SQLite
    may return a blob in a text column or a number outside the pid_t range.
    """
    if type(group_id) is not int or not 0 < group_id < 2**31 or not isinstance(identity, str):
        return "identity_invalid"
    prefix = f"{socket.gethostname()}:{group_id}:"
    token = identity.removeprefix(prefix)
    if (
        token == identity
        or not token.isascii()
        or not token.isdecimal()
        or token.startswith("0")
        or len(token) > 20
        or int(token) >= 2**64
    ):
        return "identity_invalid"
    if not isinstance(boot_id, str):
        return "boot_invalid"
    try:
        previous_boot = UUID(boot_id)
    except ValueError:
        return "boot_invalid"
    if not previous_boot.int or str(previous_boot) != boot_id:
        return "boot_invalid"
    try:
        current_boot = UUID(Path("/proc/sys/kernel/random/boot_id").read_text().strip())
        if previous_boot != current_boot:
            return None
        try:
            os.killpg(group_id, 0)
        except ProcessLookupError:
            return None
    except (OSError, ValueError):
        return "probe_failed"
    return "group_present"
