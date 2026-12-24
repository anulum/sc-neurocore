# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Hypervisor scheduler contracts

"""Verify temporal scheduling policies and historical object identity."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import List, cast

import pytest

from sc_neurocore.hypervisor import hypervisor as compatibility_surface
from sc_neurocore.hypervisor import scheduler as scheduler_owner
from sc_neurocore.hypervisor.scheduler import Scheduler, SchedulingPolicy
from sc_neurocore.hypervisor.tenant import Tenant, TenantPriority


def _tenant(
    tid: str = "t0",
    name: str = "test",
    prio: TenantPriority = TenantPriority.NORMAL,
) -> Tenant:
    return Tenant(tenant_id=tid, name=name, priority=prio)


def _active_tenant(
    tenant_id: str,
    *,
    priority: TenantPriority = TenantPriority.NORMAL,
    region_id: int = 0,
) -> Tenant:
    tenant = _tenant(tenant_id, prio=priority)
    tenant.active = True
    tenant.region_id = region_id
    return tenant


class TestScheduler:
    """Generate time slots for active tenants under each scheduling policy."""

    def _tenants(self) -> List[Tenant]:
        t0 = _tenant("t0", prio=TenantPriority.NORMAL)
        t0.active = True
        t0.region_id = 0
        t1 = _tenant("t1", prio=TenantPriority.HIGH)
        t1.active = True
        t1.region_id = 1
        return [t0, t1]

    def test_round_robin(self) -> None:
        """Round robin cuts fixed quanta and alternates tenants."""
        sched = Scheduler(SchedulingPolicy.ROUND_ROBIN)
        sched.time_quantum_cycles = 100
        slots = sched.generate_schedule(self._tenants(), 400)
        assert len(slots) == 4
        assert slots[0].tenant_id != slots[1].tenant_id

    def test_priority(self) -> None:
        """Priority scheduling places the higher-priority tenant first."""
        sched = Scheduler(SchedulingPolicy.PRIORITY)
        slots = sched.generate_schedule(self._tenants(), 1000)
        assert len(slots) > 0
        # Higher priority tenant should get scheduled first
        assert slots[0].tenant_id == "t1"

    def test_fair_share(self) -> None:
        """Fair share grants cycles in proportion to each minimum share."""
        tenants = self._tenants()
        tenants[0].qos.min_compute_share = 0.3
        tenants[1].qos.min_compute_share = 0.7
        sched = Scheduler(SchedulingPolicy.FAIR_SHARE)
        slots = sched.generate_schedule(tenants, 1000)
        total_t1 = sum(s.duration_cycles for s in slots if s.tenant_id == "t1")
        assert total_t1 > 500

    def test_edf(self) -> None:
        """Earliest deadline first schedules the tightest latency first."""
        tenants = self._tenants()
        tenants[0].qos.max_latency_us = 1000
        tenants[1].qos.max_latency_us = 100
        sched = Scheduler(SchedulingPolicy.EDF)
        slots = sched.generate_schedule(tenants, 1000)
        assert slots[0].tenant_id == "t1"  # Lower latency first

    def test_empty_tenants(self) -> None:
        """No tenants yield an empty schedule."""
        sched = Scheduler()
        assert sched.generate_schedule([], 1000) == []

    def test_priority_realtime_gets_half(self) -> None:
        """A realtime tenant receives half the budget under priority scheduling."""
        # A realtime tenant is granted a fixed 50% slice under priority
        # scheduling rather than the even per-tenant share.
        rt = _tenant("rt", prio=TenantPriority.REALTIME)
        rt.active = True
        rt.region_id = 0
        normal = _tenant("nm", prio=TenantPriority.NORMAL)
        normal.active = True
        normal.region_id = 1
        sched = Scheduler(SchedulingPolicy.PRIORITY)
        slots = sched.generate_schedule([rt, normal], 1000)
        rt_slot = next(s for s in slots if s.tenant_id == "rt")
        assert rt_slot.duration_cycles == 500

    @pytest.mark.parametrize(
        ("realtime", "others", "cycles"),
        [
            (1, 3, [5000, 1666, 1666, 1666]),
            (1, 1, [5000, 5000]),
            (2, 1, [2500, 2500, 3333]),
            (0, 3, [3333, 3333, 3333]),
            (1, 0, [5000]),
        ],
    )
    def test_the_priority_policy_leaves_no_tenant_without_cycles(
        self, realtime: int, others: int, cycles: list[int]
    ) -> None:
        """One half goes to the realtime tenants; the others share the rest equally."""
        priorities = [TenantPriority.NORMAL] * others + [TenantPriority.REALTIME] * realtime
        tenants = [
            _active_tenant(f"t{number}", priority=priority, region_id=number)
            for number, priority in enumerate(priorities)
        ]
        slots = Scheduler(SchedulingPolicy.PRIORITY).generate_schedule(tenants, 10_000)
        assert [slot.duration_cycles for slot in slots] == cycles

    @pytest.mark.parametrize(
        ("window", "cycles"),
        [(1, [1]), (3, [1, 1, 1]), (4, [2, 1, 1]), (5, [2, 1, 1, 1]), (8, [4, 1, 1, 1])],
    )
    def test_a_short_window_gives_one_cycle_to_whoever_still_fits(
        self, window: int, cycles: list[int]
    ) -> None:
        """One realtime tenant and three others: below two cycles each, the last may get none."""
        priorities = [TenantPriority.REALTIME] + [TenantPriority.NORMAL] * 3
        tenants = [
            _active_tenant(f"t{number}", priority=priority, region_id=number)
            for number, priority in enumerate(priorities)
        ]
        slots = Scheduler(SchedulingPolicy.PRIORITY).generate_schedule(tenants, window)
        assert [slot.duration_cycles for slot in slots] == cycles

    def test_slot_continuity(self) -> None:
        """Each slot starts on the cycle where the previous slot ends."""
        sched = Scheduler(SchedulingPolicy.ROUND_ROBIN)
        sched.time_quantum_cycles = 100
        slots = sched.generate_schedule(self._tenants(), 400)
        for i in range(1, len(slots)):
            assert slots[i].start_cycle == slots[i - 1].end_cycle


TURNS = [SchedulingPolicy.ROUND_ROBIN, SchedulingPolicy.EDF]


def _windows(scheduler: Scheduler, tenants: list[Tenant], *lengths: int) -> list[tuple[str, int]]:
    """Return the slots of several windows as pairs of a tenant and its cycles."""
    return [
        (slot.tenant_id, slot.duration_cycles)
        for length in lengths
        for slot in scheduler.generate_schedule(tenants, length)
    ]


@pytest.mark.parametrize("policy", TURNS)
def test_windows_of_one_quantum_reach_every_tenant(policy: SchedulingPolicy) -> None:
    """The next window goes on where the last one ended, not with the first tenant again."""
    scheduler = Scheduler(policy)
    tenants = [_active_tenant(f"t{number}", region_id=number) for number in range(3)]
    quantum = scheduler.time_quantum_cycles

    turns = _windows(scheduler, tenants, *[quantum] * 5)
    assert turns == [(name, quantum) for name in ("t0", "t1", "t2", "t0", "t1")]


@pytest.mark.parametrize("policy", TURNS)
def test_a_turn_that_a_window_cuts_goes_on_in_the_next_one(policy: SchedulingPolicy) -> None:
    """Short windows change where a turn is cut, never who runs after whom."""
    tenants = [_active_tenant("t0"), _active_tenant("t1", region_id=1)]
    cut, whole = Scheduler(policy), Scheduler(policy)
    cut.time_quantum_cycles = whole.time_quantum_cycles = 10

    pieces = _windows(cut, tenants, 4, 4, 4, 0, 11, 7)
    assert pieces == [("t0", 4), ("t0", 4), ("t0", 2), ("t1", 2), ("t1", 8), ("t0", 3), ("t0", 7)]
    assert _windows(whole, tenants, 30) == [("t0", 10), ("t1", 10), ("t0", 10)]
    assert cut.current_cycle == whole.current_cycle == 30


def test_who_leaves_or_comes_changes_nobody_elses_place() -> None:
    """The one that ran last waits longest, also when others come and go between windows."""
    scheduler = Scheduler(SchedulingPolicy.ROUND_ROBIN)
    scheduler.time_quantum_cycles = 10
    first, second, third = (_active_tenant(name) for name in ("a", "b", "c"))

    assert _windows(scheduler, [first, second], 14) == [("a", 10), ("b", 4)]
    # b leaves in the middle of its turn; a goes on with a whole one, and c joins behind it.
    assert _windows(scheduler, [first, third], 15) == [("a", 10), ("c", 5)]
    # b comes back at the end, although it stands first in the list.
    assert _windows(scheduler, [second, first, third], 25) == [("c", 5), ("a", 10), ("b", 10)]


def test_the_tightest_latency_goes_first_among_those_who_come_together() -> None:
    """Earliest deadline first orders by the latency limit, not by the list."""
    scheduler = Scheduler(SchedulingPolicy.EDF)
    scheduler.time_quantum_cycles = 10
    tenants = [_active_tenant(name) for name in ("slow", "fast", "middle")]
    for tenant, limit in zip(tenants, (900.0, 100.0, 500.0), strict=True):
        tenant.qos.max_latency_us = limit

    order = [name for name, _ in _windows(scheduler, tenants, 10, 10, 10, 10)]
    assert order == ["fast", "middle", "slow", "fast"]


def test_a_later_tenant_of_the_same_name_gets_no_turn_of_the_former_one() -> None:
    """The scheduler forgets a tenant that leaves, its place and the rest of its turn."""
    scheduler = Scheduler(SchedulingPolicy.ROUND_ROBIN)
    scheduler.time_quantum_cycles = 10
    tenants = [_active_tenant("a"), _active_tenant("b")]
    assert _windows(scheduler, tenants, 4) == [("a", 4)]

    scheduler.forget("a")
    scheduler.forget("unknown")
    assert _windows(scheduler, tenants, 20) == [("b", 10), ("a", 10)]


@pytest.mark.parametrize("quantum", [0, -1])
@pytest.mark.parametrize("policy", TURNS)
def test_a_turn_below_one_cycle_is_refused(policy: SchedulingPolicy, quantum: int) -> None:
    """Turns of no length would never fill the window."""
    scheduler = Scheduler(policy)
    tenants = [_active_tenant("t0")]
    before = scheduler.generate_schedule(tenants, 30)
    scheduler.time_quantum_cycles = quantum
    with pytest.raises(ValueError, match="^time_quantum_cycles must be at least 1$"):
        scheduler.generate_schedule(tenants, 100)
    assert (scheduler.current_cycle, scheduler.schedule) == (30, before)


@pytest.mark.parametrize("policy", SchedulingPolicy)
def test_the_clock_runs_on_and_the_last_slots_stay_while_nobody_can_run(
    policy: SchedulingPolicy,
) -> None:
    """Every window counts, one below zero counts as none, and the slots are those that ran."""
    scheduler = Scheduler(policy)
    tenants = [_active_tenant("t0"), _active_tenant("t1", region_id=1)]
    slots = scheduler.generate_schedule(tenants, 30_000)
    assert slots and scheduler.schedule == slots
    assert scheduler.generate_schedule([], 100) == []
    assert scheduler.generate_schedule([_tenant("idle")], 11) == []
    assert (scheduler.current_cycle, scheduler.schedule) == (30_111, slots)
    assert scheduler.generate_schedule(tenants, -7) == []
    assert (scheduler.current_cycle, scheduler.schedule) == (30_111, [])


def test_a_lowered_quantum_shortens_the_turn_that_is_under_way() -> None:
    """The rest of a turn is never longer than a whole one of today."""
    scheduler = Scheduler(SchedulingPolicy.ROUND_ROBIN)
    scheduler.time_quantum_cycles = 10
    tenants = [_active_tenant("a"), _active_tenant("b")]
    assert _windows(scheduler, tenants, 4) == [("a", 4)]
    scheduler.time_quantum_cycles = 3
    assert _windows(scheduler, tenants, 8) == [("a", 3), ("b", 3), ("a", 2)]


def test_inactive_tenants_are_not_scheduled() -> None:
    """An inactive tenant receives no slot."""
    tenant = Tenant("inactive", "Inactive")

    assert Scheduler().generate_schedule([tenant], 1000) == []


def test_zero_cycle_budget_produces_no_slots() -> None:
    """A zero-cycle budget produces no slots under any weighted policy."""
    tenants = [_active_tenant("t0"), _active_tenant("t1", region_id=1)]

    assert Scheduler(SchedulingPolicy.PRIORITY).generate_schedule(tenants, 0) == []
    assert Scheduler(SchedulingPolicy.FAIR_SHARE).generate_schedule(tenants, 0) == []


def test_zero_fair_share_weights_fall_back_to_even_allocation() -> None:
    """All-zero fair-share weights fall back to an even split of the budget."""
    tenants = [_active_tenant("t0"), _active_tenant("t1", region_id=1)]
    for tenant in tenants:
        tenant.qos.min_compute_share = 0.0

    slots = Scheduler(SchedulingPolicy.FAIR_SHARE).generate_schedule(tenants, 100)

    assert [slot.duration_cycles for slot in slots] == [50, 50]


def test_unknown_policy_fails_closed() -> None:
    """A corrupted policy value schedules nothing instead of guessing."""
    scheduler = Scheduler()
    scheduler.policy = cast(SchedulingPolicy, "corrupt-policy")

    assert scheduler.generate_schedule([_active_tenant("t0")], 100) == []


def test_historical_surface_reexports_owner_objects_without_wrappers() -> None:
    """The historical hypervisor module re-exports the scheduler classes themselves."""
    assert compatibility_surface.SchedulingPolicy is scheduler_owner.SchedulingPolicy
    assert compatibility_surface.ScheduleSlot is scheduler_owner.ScheduleSlot
    assert compatibility_surface.Scheduler is scheduler_owner.Scheduler


def test_scheduler_definitions_have_one_owner() -> None:
    """The scheduler module defines exactly its classes, and the historical module none."""
    facade_tree = ast.parse(Path(compatibility_surface.__file__).read_text(encoding="utf-8"))
    owner_tree = ast.parse(Path(scheduler_owner.__file__).read_text(encoding="utf-8"))

    facade_classes = {node.name for node in facade_tree.body if isinstance(node, ast.ClassDef)}
    owner_classes = {node.name for node in owner_tree.body if isinstance(node, ast.ClassDef)}

    owned_names = {"SchedulingPolicy", "ScheduleSlot", "Scheduler"}
    assert facade_classes.isdisjoint(owned_names)
    assert owner_classes == owned_names
