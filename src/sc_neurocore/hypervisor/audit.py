# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Hypervisor compliance audit trail

"""Record, filter, retain, and checksum structured hypervisor audit events."""

from __future__ import annotations

import hashlib
import json
import time
from collections import deque
from dataclasses import dataclass
from enum import Enum
from typing import Deque, List, Optional


class AuditEventType(Enum):
    """Kinds of events that the log records."""

    ACCESS_GRANTED = "access_granted"
    ACCESS_DENIED = "access_denied"
    MIGRATION = "migration"
    PREEMPTION = "preemption"
    TENANT_REGISTERED = "tenant_registered"
    TENANT_REMOVED = "tenant_removed"
    SLA_VIOLATION = "sla_violation"


@dataclass
class AuditEntry:
    """One event of the log.

    Attributes
    ----------
    event_type : AuditEventType
        Kind of the event.
    tenant_id : str
        The tenant that it concerns.
    details : str
        What happened.
    timestamp_ns : int, default=0
        Time in nanoseconds since 1970; 0 stands for the present one.
    """

    event_type: AuditEventType
    tenant_id: str
    details: str
    timestamp_ns: int = 0

    def __post_init__(self) -> None:
        """Set the time of an entry that has none."""
        if self.timestamp_ns == 0:
            self.timestamp_ns = time.time_ns()


class SecurityAuditLog:
    """Structured, append-only audit trail for compliance."""

    def __init__(self, max_entries: int = 10000) -> None:
        self.entries: Deque[AuditEntry] = deque(maxlen=max_entries)

    def log(self, event: AuditEntry) -> None:
        """Append an event; a full log loses its oldest one."""
        self.entries.append(event)

    def query(
        self, event_type: Optional[AuditEventType] = None, tenant_id: Optional[str] = None
    ) -> List[AuditEntry]:
        """Return the events of one kind, of one tenant or of both, oldest first.

        Parameters
        ----------
        event_type : Optional[AuditEventType], default=None
            Kind of the events; every kind without it.
        tenant_id : Optional[str], default=None
            Tenant of the events; every tenant without it.

        Returns
        -------
        List[AuditEntry]
            The events that fit.
        """
        results = list(self.entries)
        if event_type is not None:
            results = [e for e in results if e.event_type == event_type]
        if tenant_id is not None:
            results = [e for e in results if e.tenant_id == tenant_id]
        return results

    @property
    def count(self) -> int:
        """Number of events in the log."""
        return len(self.entries)

    def checksum(self) -> str:
        """Return a fingerprint of all events, of their details too.

        Returns
        -------
        str
            The first 16 hexadecimal digits of a SHA-256 digest.
        """
        h = hashlib.sha256()
        for entry in self.entries:
            fields = [entry.event_type.value, entry.tenant_id, entry.details, entry.timestamp_ns]
            h.update(json.dumps(fields, allow_nan=False).encode() + b"\n")
        return h.hexdigest()[:16]
