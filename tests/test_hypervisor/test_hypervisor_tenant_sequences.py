# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Any sequence of tenant operations keeps the tenants apart

"""Whatever tenants, regions and faults follow each other, no tenant reaches another one's region or state."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import settings
from hypothesis import strategies as st
from hypothesis.stateful import RuleBasedStateMachine, initialize, invariant, precondition, rule

from sc_neurocore.hypervisor.hypervisor import (
    FirewallRule,
    HWRegion,
    Hypervisor,
    HypervisorConfig,
    QoSPolicy,
    RegionState,
    SchedulingPolicy,
    Tenant,
    TenantPriority,
    TenantState,
    verify_isolation,
)

NAMES = st.sampled_from(["a", "b", "c", "d", "e"])
SIZES = st.sampled_from([64, 64, 256, 1024])
MOST_TENANTS = 4
RANGE = 0x1000


def mostly(situation: str) -> st.SearchStrategy[str]:
    """Draw a tenant that is in the situation, and now and then any name.

    Names drawn blindly almost never meet, so a preemption would hardly ever happen.
    """
    wanted = st.runner().flatmap(
        lambda run: st.sampled_from(sorted(getattr(run, situation)()) or ["a", "b"])
    )
    return st.one_of(wanted, wanted, wanted, NAMES)


class TenantLifecycle(RuleBasedStateMachine):
    """Tenants come, move, push each other out and leave, while regions fail."""

    @initialize(
        sizes=st.lists(SIZES, min_size=2, max_size=4),
        firewall=st.booleans(),
        policy=st.sampled_from(SchedulingPolicy),
        guests=st.lists(st.tuples(SIZES, st.booleans()), min_size=2, max_size=MOST_TENANTS),
    )
    def begin(
        self,
        sizes: list[int],
        firewall: bool,
        policy: SchedulingPolicy,
        guests: list[tuple[int, bool]],
    ) -> None:
        """Set up regions with address ranges side by side, and let the first tenants in."""
        self.firewall = firewall
        self.fabric = Hypervisor(
            HypervisorConfig(
                max_tenants=MOST_TENANTS,
                enable_firewall=firewall,
                scheduling_policy=policy,
                time_quantum_cycles=7,
                migration_cooldown_ns=0,
            )
        )
        for number, neurons in enumerate(sizes):
            self.fabric.add_region(HWRegion(number, neurons, neurons * 16, number * RANGE, RANGE))
        self.tenants: dict[str, Tenant] = {}
        self.holds: dict[str, int] = {}
        self.saved: dict[str, float] = {}
        self.faulted: set[int] = set()
        self.registrations = 0
        for name, (neurons, preemptible) in zip("abcd", guests, strict=False):
            self.register(name, neurons, preemptible, TenantPriority.NORMAL)
        self.allocate("a")

    def holding(self) -> set[str]:
        """Return the tenants that hold a region."""
        return set(self.holds)

    def waiting(self) -> set[str]:
        """Return the tenants without a region."""
        return self.tenants.keys() - self.holds.keys()

    def pushed_out(self) -> set[str]:
        """Return the tenants with a saved state."""
        return set(self.saved)

    def fits(self, name: str, region: int) -> bool:
        """Return whether the region has the neurons that the tenant asks for."""
        return self.tenants[name].qos.max_neurons <= self.fabric.regions[region].num_neurons

    def is_free(self, region: int) -> bool:
        """Return whether nobody holds the region and it has not failed."""
        return region not in self.holds.values() and region not in self.faulted

    @rule(
        name=NAMES,
        neurons=SIZES,
        preemptible=st.booleans(),
        priority=st.sampled_from(TenantPriority),
    )
    def register(
        self, name: str, neurons: int, preemptible: bool, priority: TenantPriority
    ) -> None:
        """Register a tenant whose voltages name it; a taken name and a full house are refused."""
        self.registrations += 1
        tenant = Tenant(
            name,
            f"registration {self.registrations}",
            priority=priority,
            qos=QoSPolicy(max_neurons=neurons, max_synapses=neurons * 16, preemptible=preemptible),
            state=TenantState(neuron_voltages=np.array([float(self.registrations)])),
        )
        accepted = name not in self.tenants and len(self.tenants) < MOST_TENANTS
        assert self.fabric.register_tenant(tenant) is accepted
        if accepted:
            self.tenants[name] = tenant

    @rule(name=NAMES, region=st.sampled_from([None, 0, 1]), active=st.booleans())
    def bring_a_region_along(self, name: str, region: int | None, active: bool) -> None:
        """Refuse a tenant that says it holds a region or runs already; nothing changes."""
        if region is not None or active:
            visitor = Tenant(name, "visitor", region_id=region, active=active)
            assert self.fabric.register_tenant(visitor) is False

    @rule(region=st.integers(0, 4), neurons=SIZES)
    def replace_region(self, region: int, neurons: int) -> None:
        """Put a new region in the place of one that is free or lost, never of one in use."""
        if region not in self.fabric.regions:
            return
        new = HWRegion(region, neurons, neurons * 16, region * RANGE, RANGE)
        if region in self.holds.values():
            with pytest.raises(ValueError, match="^a region that a tenant holds"):
                self.fabric.add_region(new)
        else:
            self.fabric.add_region(new)
            self.faulted.discard(region)

    @rule(
        region=st.integers(0, 4),
        shift=st.integers(1 - RANGE, RANGE - 1),
        number=st.integers(0, 5),
    )
    def add_region_across_another(self, region: int, shift: int, number: int) -> None:
        """Refuse a region that reaches into another one, as a new one and in place of a free one."""
        known = dict(self.fabric.regions)
        if region in known and region != number and number not in self.holds.values():
            across = HWRegion(number, 64, 1024, max(0, region * RANGE + shift), RANGE)
            with pytest.raises(ValueError, match="^the region has addresses of region [0-4]$"):
                self.fabric.add_region(across)
            assert self.fabric.regions == known

    @rule(name=mostly("waiting"))
    def allocate(self, name: str) -> None:
        """Take the first free region that is large enough, or keep the one already held."""
        given = self.fabric.allocate(name)
        if name in self.tenants and name not in self.holds:
            free = [r for r in self.fabric.regions if self.is_free(r) and self.fits(name, r)]
            if free:
                self.holds[name] = free[0]
        assert given == self.holds.get(name)

    @rule(name=mostly("holding"))
    def release(self, name: str) -> None:
        """Give the region back; without one there is nothing to give."""
        assert self.fabric.deallocate(name) is (name in self.holds)
        self.holds.pop(name, None)

    @rule(name=mostly("pushed_out"))
    def remove(self, name: str) -> None:
        """Take the tenant away with everything the hypervisor kept for it."""
        assert self.fabric.remove_tenant(name) is (name in self.tenants)
        for record in (self.tenants, self.holds, self.saved):
            record.pop(name, None)

    @rule(victim=mostly("holding"), preemptor=mostly("waiting"))
    def preempt(self, victim: str, preemptor: str) -> None:
        """Push out only a tenant that allows it, for one that waits and fits."""
        allowed = (
            victim in self.holds
            and preemptor in self.tenants
            and preemptor not in self.holds
            and self.tenants[victim].qos.preemptible
            and self.fits(preemptor, self.holds[victim])
        )
        event = self.fabric.preempt(victim, preemptor, cycle=11)
        assert (event is not None) is allowed
        if event is not None:
            assert (event.victim_id, event.preemptor_id, event.cycle) == (victim, preemptor, 11)
            self.holds[preemptor] = self.holds.pop(victim)
            state = self.tenants[victim].state
            assert state is not None and state.neuron_voltages is not None
            self.saved[victim] = float(state.neuron_voltages[0])

    @rule(name=mostly("pushed_out"))
    def restore(self, name: str) -> None:
        """Give a tenant the state that was saved for it, never the state of another one."""
        if name not in self.tenants:
            return
        tenant = self.tenants[name]
        assert self.fabric.preemption.restore_preempted(tenant) is (name in self.saved)
        if name in self.saved:
            assert tenant.state is not None and tenant.state.neuron_voltages is not None
            assert tenant.state.neuron_voltages[0] == self.saved.pop(name)

    @rule(name=mostly("holding"), region=st.integers(0, 4))
    def migrate(self, name: str, region: int) -> None:
        """Move a tenant to a free region that is large enough; otherwise it stays where it is."""
        known = name in self.holds and region in self.fabric.regions
        allowed = known and self.is_free(region) and self.fits(name, region)
        assert self.fabric.migrate(name, region).success is allowed
        if allowed:
            self.holds[name] = region

    @precondition(lambda self: 2 * len(self.faulted) < len(self.fabric.regions))
    @rule(region=st.integers(0, 4))
    def fail(self, region: int) -> None:
        """Lose a region for good; the tenant on it loses its place."""
        assert self.fabric.mark_region_faulted(region) is (region in self.fabric.regions)
        if region in self.fabric.regions:
            self.faulted.add(region)
            self.holds = {name: held for name, held in self.holds.items() if held != region}

    @precondition(lambda self: self.holds)
    @rule(cycles=st.integers(32, 90))
    def schedule(self, cycles: int) -> None:
        """Give cycles to every tenant that holds a region and to no other, one after another."""
        slots = self.fabric.schedule(cycles)
        assert slots and slots[-1].end_cycle <= cycles
        assert [slot.start_cycle for slot in slots] == [0, *(slot.end_cycle for slot in slots[:-1])]
        assert all(self.holds[slot.tenant_id] == slot.region_id for slot in slots)
        assert {slot.tenant_id for slot in slots} == set(self.holds)

    @invariant()
    def every_side_names_the_same_holder(self) -> None:
        """Check that tenants, regions and the status agree on who holds what."""
        assert self.fabric.tenants == self.tenants
        for name, tenant in self.tenants.items():
            assert tenant.region_id == self.holds.get(name)
            assert tenant.active is (name in self.holds)
        holder = {region: name for name, region in self.holds.items()}
        assert len(holder) == len(self.holds)
        for number, region in self.fabric.regions.items():
            assert region.tenant_id == holder.get(number)
            expected = RegionState.ALLOCATED if number in holder else RegionState.FREE
            assert region.state is (RegionState.FAULTED if number in self.faulted else expected)
        status = self.fabric.status()
        assert status["active_tenants"] == len(self.holds)
        assert status["free_regions"] == sum(self.is_free(r) for r in self.fabric.regions)
        assert sorted(self.fabric.get_faulted_regions()) == sorted(self.faulted)

    @invariant()
    def nobody_holds_a_region_that_is_too_small(self) -> None:
        """Check that a region has the neurons that its tenant was promised."""
        assert all(self.fits(name, region) for name, region in self.holds.items())

    @invariant()
    def only_the_holder_reaches_a_region(self) -> None:
        """Check the first and the last address of each region for every tenant."""
        assert verify_isolation(self.fabric.firewall, self.fabric.regions) == []
        assert len(self.fabric.firewall.rules) == (len(self.holds) if self.firewall else 0)
        for number in self.fabric.regions:
            for address in (number * RANGE, (number + 1) * RANGE - 1):
                for name in self.tenants:
                    mine = self.holds.get(name) == number
                    assert self.fabric.check_access(name, address) is (mine or not self.firewall)

    @invariant()
    def a_saved_state_belongs_to_a_tenant_that_is_here(self) -> None:
        """Check that the hypervisor keeps no state of a tenant that has left."""
        assert set(self.fabric.preemption.saved_states) == set(self.saved)


TestTenantLifecycle = TenantLifecycle.TestCase
TestTenantLifecycle.settings = settings(max_examples=200, stateful_step_count=30, deadline=None)


def test_a_tenant_is_released_when_its_region_has_left_the_fabric() -> None:
    """Nobody can be pushed out of a missing region, and the holder can still leave it."""
    fabric = Hypervisor()
    fabric.add_region(HWRegion(0, 64, 1024, 0, RANGE))
    fabric.register_tenant(Tenant("a", "holder", qos=QoSPolicy(max_neurons=64, max_synapses=1024)))
    fabric.register_tenant(Tenant("b", "waiting", qos=QoSPolicy(max_neurons=64, max_synapses=1024)))
    assert fabric.allocate("a") == 0
    del fabric.regions[0]
    assert fabric.preempt("a", "b", cycle=1) is None
    assert fabric.deallocate("a") is True
    assert (fabric.tenants["a"].region_id, fabric.tenants["a"].active) == (None, False)
    assert fabric.firewall.rules == []


def fabric_with_a_holder(synapses_wanted: int) -> Hypervisor:
    """Return a fabric whose only region is held by ``a`` while ``b`` waits for as many synapses."""
    fabric = Hypervisor()
    fabric.add_region(HWRegion(0, 64, 1024, 0, RANGE))
    for name, synapses in (("a", 1024), ("b", synapses_wanted)):
        qos = QoSPolicy(max_neurons=64, max_synapses=synapses)
        assert fabric.register_tenant(Tenant(name, name, qos=qos))
    assert fabric.allocate("a") == 0
    return fabric


@pytest.mark.parametrize("pushed_out", [False, True], ids=["holding", "pushed_out"])
def test_a_removed_tenant_leaves_no_firewall_rule(pushed_out: bool) -> None:
    """The next tenant with the same id reaches no address that the former one could reach."""
    fabric = fabric_with_a_holder(1024)
    outside = 5 * RANGE
    fabric.firewall.add_rule(FirewallRule("a", outside, RANGE))
    if pushed_out:
        assert fabric.preempt("a", "b", cycle=1) is not None
    assert fabric.check_access("a", outside) is True
    assert fabric.remove_tenant("a") is True
    assert fabric.register_tenant(Tenant("a", "successor"))
    assert fabric.check_access("a", outside) is False
    assert [rule.tenant_id for rule in fabric.firewall.rules] == (["b"] if pushed_out else [])


@pytest.mark.parametrize(("synapses_wanted", "handed_over"), [(1024, True), (1025, False)])
def test_a_region_with_too_few_synapses_is_not_handed_over(
    synapses_wanted: int, handed_over: bool
) -> None:
    """A preemptor gets the region only when the region has the synapses its policy asks for."""
    fabric = fabric_with_a_holder(synapses_wanted)
    assert (fabric.preempt("a", "b", cycle=1) is not None) is handed_over
    held = {name: tenant.region_id for name, tenant in fabric.tenants.items()}
    assert held == ({"a": None, "b": 0} if handed_over else {"a": 0, "b": None})


def test_a_new_tenant_takes_no_turn_from_the_former_one_of_its_name() -> None:
    """Removing a tenant also removes its place in the queue of the scheduler."""
    fabric = Hypervisor(
        HypervisorConfig(scheduling_policy=SchedulingPolicy.ROUND_ROBIN, time_quantum_cycles=10)
    )
    small = QoSPolicy(max_neurons=64, max_synapses=1024)
    for number, name in enumerate("ab"):
        fabric.add_region(HWRegion(number, 64, 1024, number * RANGE, RANGE))
        assert fabric.register_tenant(Tenant(name, "first", qos=small))
        assert fabric.allocate(name) == number
    assert [slot.tenant_id for slot in fabric.schedule(4)] == ["a"]

    assert fabric.remove_tenant("a")
    assert fabric.register_tenant(Tenant("a", "second", qos=small))
    assert fabric.allocate("a") == 0
    slots = [(slot.tenant_id, slot.duration_cycles) for slot in fabric.schedule(20)]
    assert slots == [("b", 10), ("a", 10)]
