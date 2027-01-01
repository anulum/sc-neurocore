# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Neuromorphic Hypervisor (Multi-Tenant FPGA/ASIC Scheduler)

"""Multi-tenant neuromorphic hypervisor with hard isolation.

Enables multiple SC networks to share the same FPGA/ASIC fabric with:

- **Spatial partitioning**: Non-overlapping hardware regions per tenant
- **Temporal partitioning**: Time-sliced scheduling with preemption
- **Bitstream firewalls**: AXI address-range isolation preventing
  cross-tenant memory/register access
- **Dynamic migration**: Live migration of tenants between dies/regions
  with state checkpoint/restore
- **QoS enforcement**: Per-tenant bandwidth, latency, and compute quotas

Architecture:

    ┌──────────────────────────────────────┐
    │          Hypervisor Scheduler         │
    │  ┌─────────┐ ┌─────────┐ ┌─────────┐│
    │  │ Tenant A │ │ Tenant B │ │ Tenant C ││
    │  │ (BCI)   │ │ (Vision) │ │ (Audio) ││
    │  └────┬────┘ └────┬────┘ └────┬────┘│
    │       │           │           │      │
    │  ┌────▼───────────▼───────────▼────┐ │
    │  │     Bitstream Firewall Layer     │ │
    │  └────┬───────────┬───────────┬────┘ │
    │       │           │           │      │
    │  ┌────▼────┐ ┌────▼────┐ ┌────▼────┐│
    │  │Region 0 │ │Region 1 │ │Region 2 ││
    │  │AXI+AER  │ │AXI+AER  │ │AXI+AER  ││
    │  └─────────┘ └─────────┘ └─────────┘│
    └──────────────────────────────────────┘

Compatible with:
- ``hdl/sc_axis_interface.v`` — AXI-Stream wrappers
- ``hdl/sc_aer_router.v`` — AER spike routing
- ``chiplet_gen/`` — multi-die topology
- ``dynamic_adaptation/`` — runtime adaptation hooks
"""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from sc_neurocore.hypervisor.accounting import (
    ResourceAccounting as ResourceAccounting,
    UsageRecord as UsageRecord,
)
from sc_neurocore.hypervisor.audit import (
    AuditEntry as AuditEntry,
    AuditEventType as AuditEventType,
    SecurityAuditLog as SecurityAuditLog,
)
from sc_neurocore.hypervisor.isolation import (
    BitstreamFirewall as BitstreamFirewall,
    FirewallRule as FirewallRule,
    verify_isolation as verify_isolation,
)
from sc_neurocore.hypervisor.migration import (
    MigrationEngine as MigrationEngine,
    MigrationRequest as MigrationRequest,
    MigrationResult as MigrationResult,
)
from sc_neurocore.hypervisor.preemption import (
    PreemptionEvent as PreemptionEvent,
    PreemptionManager as PreemptionManager,
)
from sc_neurocore.hypervisor.qos_monitor import (
    BandwidthMeter as BandwidthMeter,
    SLAMonitor as SLAMonitor,
    SLAViolation as SLAViolation,
)
from sc_neurocore.hypervisor.region import (
    HWRegion as HWRegion,
    RegionHealth as RegionHealth,
    RegionState as RegionState,
    select_region_multi_die as select_region_multi_die,
)
from sc_neurocore.hypervisor.scheduler import (
    ScheduleSlot as ScheduleSlot,
    Scheduler as Scheduler,
    SchedulingPolicy as SchedulingPolicy,
)
from sc_neurocore.hypervisor.tenant import (
    QoSPolicy as QoSPolicy,
    Tenant as Tenant,
    TenantPriority as TenantPriority,
    TenantState as TenantState,
)

# ── Hypervisor ──────────────────────────────────────────────────────


@dataclass
class HypervisorConfig:
    """Hypervisor configuration.

    Attributes
    ----------
    max_tenants : int, default=16
        Most tenants that may be registered.
    scheduling_policy : SchedulingPolicy, default=SchedulingPolicy.PRIORITY
        How the cycles are divided.
    time_quantum_cycles : int, default=10000
        Length of a turn of the policies that hand out turns.
    migration_cooldown_ns : int, default=1_000_000_000
        Time after a migration in which the tenant is not moved again; 0 allows every move.
    enable_firewall : bool, default=True
        Whether a tenant reaches only the addresses of its region.
    """

    max_tenants: int = 16
    scheduling_policy: SchedulingPolicy = SchedulingPolicy.PRIORITY
    time_quantum_cycles: int = 10000
    migration_cooldown_ns: int = 1_000_000_000  # 1s
    enable_firewall: bool = True


class Hypervisor:
    """Multi-tenant neuromorphic hypervisor.

    Manages tenant lifecycle, hardware allocation, scheduling,
    firewall enforcement, and live migration.
    """

    def __init__(self, config: Optional[HypervisorConfig] = None) -> None:
        self.config = config or HypervisorConfig()
        self.regions: Dict[int, HWRegion] = {}
        self.tenants: Dict[str, Tenant] = {}
        self.scheduler = Scheduler(self.config.scheduling_policy)
        self.scheduler.time_quantum_cycles = self.config.time_quantum_cycles
        self.firewall = BitstreamFirewall()
        self.migration_engine = MigrationEngine()
        self.preemption = PreemptionManager()
        self.uptime_ns: int = 0
        self._moved_ns: Dict[str, int] = {}

    def add_region(self, region: HWRegion) -> None:
        """Register a hardware region, or put a new one in the place of one that nobody holds.

        Parameters
        ----------
        region : HWRegion
            Region under its own number.

        Raises
        ------
        ValueError
            If a tenant holds the region of that number, or if a region of another number has
            an address of the new one. The new one would be free, and a second tenant could move
            in beside the first.
        """
        known = self.regions.get(region.region_id)
        if known is not None and known.tenant_id is not None:
            raise ValueError("a region that a tenant holds cannot be replaced")
        for number, other in self.regions.items():
            if number != region.region_id and other.shares_address(region):
                raise ValueError(f"the region has addresses of region {number}")
        self.regions[region.region_id] = region

    def register_tenant(self, tenant: Tenant) -> bool:
        """Register a new tenant, which holds nothing until it is given a region.

        Parameters
        ----------
        tenant : Tenant
            Tenant under an id that is not taken.

        Returns
        -------
        bool
            False, with nothing changed, when the house is full, the id is taken, or the
            tenant comes with a region or marked as active. Only :meth:`allocate` gives a
            region; one that a tenant brought along could be another tenant's.
        """
        if tenant.region_id is not None or tenant.active:
            return False
        if len(self.tenants) >= self.config.max_tenants:
            return False
        if tenant.tenant_id in self.tenants:
            return False
        tenant.created_ns = time.time_ns()
        self.tenants[tenant.tenant_id] = tenant
        return True

    def allocate(self, tenant_id: str) -> Optional[int]:
        """Allocate a free region to a tenant.

        Parameters
        ----------
        tenant_id : str
            Registered tenant.

        Returns
        -------
        Optional[int]
            The region id. A tenant that already holds a region keeps it: its id is returned
            and no second region or firewall rule is taken. None for an unknown tenant or when
            no free region fits the tenant's QoS.
        """
        tenant = self.tenants.get(tenant_id)
        if tenant is None:
            return None
        if tenant.region_id is not None:
            return tenant.region_id

        # Find a free region that fits the QoS
        for rid, region in self.regions.items():
            if not region.is_free:
                continue
            if not region.fits(tenant.qos):
                continue
            # Allocate
            region.state = RegionState.ALLOCATED
            region.tenant_id = tenant_id
            tenant.region_id = rid
            tenant.active = True

            # Set up firewall
            if self.config.enable_firewall:
                self.firewall.add_rule(
                    FirewallRule(
                        tenant_id,
                        region.axi_base_addr,
                        region.axi_size,
                    )
                )
            return rid
        return None

    def deallocate(self, tenant_id: str) -> bool:
        """Release a tenant's hardware region."""
        tenant = self.tenants.get(tenant_id)
        if tenant is None or tenant.region_id is None:
            return False

        region = self.regions.get(tenant.region_id)
        if region is not None:
            region.state = RegionState.FREE
            region.tenant_id = None

        self.firewall.remove_tenant_rules(tenant_id)
        tenant.region_id = None
        tenant.active = False
        return True

    def remove_tenant(self, tenant_id: str) -> bool:
        """Remove a tenant with its region, its firewall rules, its turn and its saved state.

        A later tenant may use the same id; it must not find anything of the former one. A tenant
        that was pushed out holds no region, but it may still have rules outside the lost one.
        """
        self.deallocate(tenant_id)
        self.firewall.remove_tenant_rules(tenant_id)
        self.preemption.forget(tenant_id)
        self.scheduler.forget(tenant_id)
        self._moved_ns.pop(tenant_id, None)
        return self.tenants.pop(tenant_id, None) is not None

    def preempt(self, victim_id: str, preemptor_id: str, cycle: int) -> Optional[PreemptionEvent]:
        """Hand the victim's region to the preemptor, moving the firewall rule with it.

        Parameters
        ----------
        victim_id : str
            Tenant that holds a region and loses it; its state is saved for a later restore. Its
            QoS policy must allow this (``preemptible``).
        preemptor_id : str
            Tenant that holds no region and receives the victim's, which must fit its QoS.
        cycle : int
            Cycle recorded with the event.

        Returns
        -------
        Optional[PreemptionEvent]
            The event. None, with nothing changed, when either tenant is unknown, the victim
            holds no region or may not be preempted, the preemptor already holds a region, or
            the victim's region is too small for it.
        """
        victim = self.tenants.get(victim_id)
        preemptor = self.tenants.get(preemptor_id)
        if victim is None or preemptor is None:
            return None
        if victim.region_id is None or preemptor.region_id is not None:
            return None
        region = self.regions.get(victim.region_id)
        if region is None or not victim.qos.preemptible or not region.fits(preemptor.qos):
            return None
        firewall = self.firewall if self.config.enable_firewall else None
        return self.preemption.preempt(victim, preemptor, region, cycle, firewall=firewall)

    def schedule(self, num_cycles: int) -> List[ScheduleSlot]:
        """Generate a schedule for active tenants."""
        active = [t for t in self.tenants.values() if t.active]
        return self.scheduler.generate_schedule(active, num_cycles)

    def migrate(self, tenant_id: str, target_region_id: int) -> MigrationResult:
        """Migrate a tenant to a different region.

        Parameters
        ----------
        tenant_id : str
            The tenant to move.
        target_region_id : int
            Number of the region it goes to.

        Returns
        -------
        MigrationResult
            The migration, or the reason of a refusal. ``cooldown`` means that the tenant moved
            less than ``migration_cooldown_ns`` ago.
        """
        tenant = self.tenants.get(tenant_id)
        if tenant is None or tenant.region_id is None:
            return MigrationResult(False, tenant_id or "", -1, target_region_id, reason="not_found")

        source = self.regions.get(tenant.region_id)
        target = self.regions.get(target_region_id)
        if source is None or target is None:
            return MigrationResult(False, tenant_id, -1, target_region_id, reason="invalid_region")
        moved = self._moved_ns.get(tenant_id)
        if moved is not None and time.monotonic_ns() - moved < self.config.migration_cooldown_ns:
            return MigrationResult(
                False, tenant_id, source.region_id, target_region_id, reason="cooldown"
            )

        firewall = self.firewall if self.config.enable_firewall else None
        result = self.migration_engine.migrate(tenant, source, target, firewall)
        if result.success:
            self._moved_ns[tenant_id] = time.monotonic_ns()
        return result

    def check_access(self, tenant_id: str, addr: int, is_write: bool = False) -> bool:
        """Check if a tenant can access an address (firewall)."""
        if not self.config.enable_firewall:
            return True
        return self.firewall.check_access(tenant_id, addr, is_write)

    def status(self) -> Dict[str, Any]:
        """Get hypervisor status."""
        free_regions = sum(1 for r in self.regions.values() if r.is_free)
        active_tenants = sum(1 for t in self.tenants.values() if t.active)
        return {
            "total_regions": len(self.regions),
            "free_regions": free_regions,
            "total_tenants": len(self.tenants),
            "active_tenants": active_tenants,
            "firewall_violations": self.firewall.violation_count,
            "migrations": len(self.migration_engine.history),
            "scheduling_policy": self.config.scheduling_policy.value,
        }

    def tenant_report(self, tenant_id: str) -> Optional[Dict[str, Any]]:
        """Get a report for one tenant."""
        t = self.tenants.get(tenant_id)
        if t is None:
            return None
        return {
            "tenant_id": t.tenant_id,
            "name": t.name,
            "priority": t.priority.value,
            "region_id": t.region_id,
            "active": t.active,
            "total_spikes": t.total_spikes,
            "total_cycles": t.total_cycles,
            "qos_bandwidth_mbps": t.qos.max_bandwidth_mbps,
            "qos_latency_us": t.qos.max_latency_us,
        }

    def compute_utilisation(self) -> Dict[int, float]:
        """Compute utilisation fraction per region."""
        result = {}
        for rid, region in self.regions.items():
            if region.is_free:
                result[rid] = 0.0
            elif region.tenant_id:
                tenant = self.tenants.get(region.tenant_id)
                if tenant and tenant.qos:
                    result[rid] = min(1.0, tenant.qos.max_neurons / max(region.num_neurons, 1))
                else:
                    result[rid] = 1.0
            else:
                result[rid] = 0.0
        return result

    def check_overcommit(self) -> bool:
        """Check if total tenant QoS exceeds fabric capacity."""
        total_neurons_needed = sum(t.qos.max_neurons for t in self.tenants.values() if t.active)
        total_neurons_available = sum(r.num_neurons for r in self.regions.values())
        return total_neurons_needed > total_neurons_available

    def get_faulted_regions(self) -> List[int]:
        """List regions in FAULTED state."""
        return [rid for rid, r in self.regions.items() if r.state == RegionState.FAULTED]

    def mark_region_faulted(self, region_id: int) -> bool:
        """Mark a region as faulted and evict its tenant."""
        region = self.regions.get(region_id)
        if region is None:
            return False
        if region.tenant_id:
            self.deallocate(region.tenant_id)
        region.state = RegionState.FAULTED
        return True


# ── Admission Control (Gap 6) ───────────────────────────────────────


def _all_placed(policies: Sequence[QoSPolicy], regions: Sequence[HWRegion]) -> bool:
    """Return whether every policy can have a region of its own that fits it."""
    holder: Dict[int, int] = {}

    def place(number: int, tried: set[int]) -> bool:
        """Find a region for a policy, and move an earlier one to another if needed."""
        for index, region in enumerate(regions):
            if index not in tried and region.fits(policies[number]):
                tried.add(index)
                if index not in holder or place(holder[index], tried):
                    holder[index] = number
                    return True
        return False

    return all(place(number, set()) for number in range(len(policies)))


def admission_check(
    tenant: Tenant,
    regions: Dict[int, HWRegion],
    existing_tenants: Dict[str, Tenant],
) -> Tuple[bool, str]:
    """Check if a new tenant can be admitted without overcommitting.

    Parameters
    ----------
    tenant : Tenant
        The tenant that asks to come in.
    regions : Dict[int, HWRegion]
        Regions of the fabric.
    existing_tenants : Dict[str, Tenant]
        Tenants that are registered. Those without a region, new or pushed out, wait for one.

    Returns
    -------
    Tuple[bool, str]
        Whether the tenant can be admitted, and the reason.

    Notes
    -----
    A tenant is refused when its id is in use, when the least compute shares of all tenants
    would exceed the whole, when no free region has its neurons and synapses, and when its
    region would be missing for a tenant that already waits.
    """
    if tenant.tenant_id in existing_tenants:
        return False, "tenant_id_in_use"
    taken = math.fsum(t.qos.min_compute_share for t in existing_tenants.values())
    if taken + tenant.qos.min_compute_share > 1.0 + 1e-9:
        return False, f"insufficient_compute_share: need={tenant.qos.min_compute_share}"

    required = tenant.qos.max_neurons
    free = [region for region in regions.values() if region.is_free]
    free_capacity = sum(r.num_neurons for r in free)
    if required > free_capacity:
        return False, f"insufficient_neurons: need={required}, free={free_capacity}"
    if not any(region.fits(tenant.qos) for region in free):
        return False, "no_single_region_large_enough"

    waiting = [t.qos for t in existing_tenants.values() if t.region_id is None]
    placeable = [qos for qos in waiting if any(region.fits(qos) for region in free)]
    if not _all_placed([*placeable, tenant.qos], free):
        return False, "regions_needed_by_waiting_tenants"
    return True, "admitted"


# ── Migration Throttle (Gap 10) ─────────────────────────────────────


@dataclass
class MigrationThrottle:
    """Rate-limits migration requests to prevent storms."""

    max_per_window: int = 5
    window_ns: int = 10_000_000_000  # 10s
    _timestamps: List[int] = field(default_factory=list)

    def allow(self) -> bool:
        """Check if a migration is allowed under the rate limit."""
        now = time.time_ns()
        cutoff = now - self.window_ns
        self._timestamps = [t for t in self._timestamps if t > cutoff]
        return len(self._timestamps) < self.max_per_window

    def record(self) -> None:
        """Record one migration at the current time."""
        self._timestamps.append(time.time_ns())

    @property
    def recent_count(self) -> int:
        """Return the number of migrations recorded inside the window."""
        now = time.time_ns()
        cutoff = now - self.window_ns
        return sum(1 for t in self._timestamps if t > cutoff)
