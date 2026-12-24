# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Hypervisor temporal scheduler

"""Allocate bounded cycle windows under supported tenant scheduling policies."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import List

from sc_neurocore.hypervisor.tenant import Tenant, TenantPriority


class SchedulingPolicy(Enum):
    """How the scheduler divides the cycles among active tenants."""

    PRIORITY = "priority"
    ROUND_ROBIN = "round_robin"
    FAIR_SHARE = "fair_share"
    EDF = "earliest_deadline_first"


@dataclass
class ScheduleSlot:
    """One time slot in the schedule."""

    tenant_id: str
    region_id: int
    start_cycle: int
    duration_cycles: int

    @property
    def end_cycle(self) -> int:
        """Return the first cycle after the slot."""
        return self.start_cycle + self.duration_cycles


class Scheduler:
    """Divide windows of cycles among tenants, one window after another.

    The priority and the fair-share policy divide every window anew. Round robin and
    earliest deadline first keep a queue: the first tenant runs for one time quantum and
    goes to the end, and a turn that a window cuts short goes on in the next one. Between
    two turns of a tenant every other one runs at most once, however short the windows
    are. Who comes later joins at the end; those who come together line up as listed, or
    by their latency limit under earliest deadline first.

    Parameters
    ----------
    policy : SchedulingPolicy, default=SchedulingPolicy.PRIORITY
        How the cycles of a window are divided.

    Notes
    -----
    ``time_quantum_cycles`` is the longest turn of one tenant under round robin and
    earliest deadline first. ``schedule`` holds the slots of the last window in which
    somebody could run, and ``current_cycle`` the cycles of all windows so far, which is
    where the next window begins. A window that is refused does not count.
    """

    def __init__(self, policy: SchedulingPolicy = SchedulingPolicy.PRIORITY) -> None:
        self.policy = policy
        self.time_quantum_cycles: int = 10000
        self.schedule: List[ScheduleSlot] = []
        self.current_cycle: int = 0
        self._queue: list[str] = []
        self._turn_left: int = 0  # rest of the first tenant's turn; 0 for a turn not begun

    def generate_schedule(self, tenants: List[Tenant], num_cycles: int) -> List[ScheduleSlot]:
        """Divide the next window among the tenants that are active and hold a region.

        Parameters
        ----------
        tenants : List[Tenant]
            All tenants; the inactive ones and those without a region are passed over.
        num_cycles : int
            Length of the window; a negative one counts as none.

        Returns
        -------
        List[ScheduleSlot]
            Slots without gaps, counted from the first cycle of this window. Empty when
            nobody can run.

        Raises
        ------
        ValueError
            If round robin or earliest deadline first is asked for turns below one cycle.
        """
        in_turns = self.policy in (SchedulingPolicy.ROUND_ROBIN, SchedulingPolicy.EDF)
        if in_turns and self.time_quantum_cycles < 1:
            raise ValueError("time_quantum_cycles must be at least 1")
        self.current_cycle += max(num_cycles, 0)
        if not tenants:
            return []
        active = [t for t in tenants if t.active and t.region_id is not None]
        if not active:
            return []

        if self.policy == SchedulingPolicy.ROUND_ROBIN:
            return self._round_robin(active, num_cycles)
        elif self.policy == SchedulingPolicy.PRIORITY:
            return self._priority(active, num_cycles)
        elif self.policy == SchedulingPolicy.FAIR_SHARE:
            return self._fair_share(active, num_cycles)
        elif self.policy == SchedulingPolicy.EDF:
            return self._edf(active, num_cycles)
        return []

    def forget(self, tenant_id: str) -> None:
        """Take a tenant that leaves out of the queue.

        Parameters
        ----------
        tenant_id : str
            Id that a later tenant may use again; that one joins at the end like any other.
        """
        if tenant_id in self._queue:
            self._line_up([waiting for waiting in self._queue if waiting != tenant_id])

    def _line_up(self, present: List[str]) -> None:
        """Keep who waits and is still present, and let the others join at the end."""
        first = self._queue[:1]
        self._queue = [waiting for waiting in self._queue if waiting in present]
        self._queue += [tenant for tenant in present if tenant not in self._queue]
        if self._queue[:1] != first:
            self._turn_left = 0

    def _round_robin(self, tenants: List[Tenant], total: int) -> List[ScheduleSlot]:
        by_id = {tenant.tenant_id: tenant for tenant in tenants}
        self._line_up(list(by_id))
        slots = []
        cycle = 0
        while cycle < total:
            t = by_id[self._queue[0]]
            turn = min(self._turn_left or self.time_quantum_cycles, self.time_quantum_cycles)
            dur = min(turn, total - cycle)
            slots.append(ScheduleSlot(t.tenant_id, t.region_id or 0, cycle, dur))
            cycle += dur
            self._turn_left = turn - dur
            if not self._turn_left:
                self._queue.append(self._queue.pop(0))
        self.schedule = slots
        return slots

    def _priority(self, tenants: List[Tenant], total: int) -> List[ScheduleSlot]:
        sorted_t = sorted(tenants, key=lambda t: t.priority.value)
        n_realtime = sum(1 for t in tenants if t.priority == TenantPriority.REALTIME)
        realtime = total // 2 // max(n_realtime, 1)  # Realtime tenants share 50%
        # The others share what is left, so that the last of them is not left without cycles.
        left = (total - realtime * n_realtime) // max(len(tenants) - n_realtime, 1)
        other = min(total // len(tenants), left)
        slots = []
        cycle = 0
        for t in sorted_t:
            share = max(1, realtime if t.priority == TenantPriority.REALTIME else other)
            dur = min(share, total - cycle)
            if dur > 0:
                slots.append(ScheduleSlot(t.tenant_id, t.region_id or 0, cycle, dur))
                cycle += dur
        self.schedule = slots
        return slots

    def _fair_share(self, tenants: List[Tenant], total: int) -> List[ScheduleSlot]:
        total_share = sum(t.qos.min_compute_share for t in tenants)
        slots = []
        cycle = 0
        for t in tenants:
            frac = t.qos.min_compute_share / total_share if total_share > 0 else 1.0 / len(tenants)
            dur = int(total * frac)
            dur = min(dur, total - cycle)
            if dur > 0:
                slots.append(ScheduleSlot(t.tenant_id, t.region_id or 0, cycle, dur))
                cycle += dur
        self.schedule = slots
        return slots

    def _edf(self, tenants: List[Tenant], total: int) -> List[ScheduleSlot]:
        sorted_t = sorted(tenants, key=lambda t: t.qos.max_latency_us)
        return self._round_robin(sorted_t, total)
