# Hypervisor

Multi-tenant neuromorphic hypervisor. Manages isolated workloads on shared
FPGA resources with resource quotas, priority preemption, and health monitoring.

## Quick Start

```python
from sc_neurocore.hypervisor.hypervisor import (
    HWRegion, Hypervisor, HypervisorConfig, QoSPolicy, Tenant,
)
```

## Isolation

- A tenant holds at most one region: `allocate` for a tenant that already holds
  one returns that region's id and takes nothing more.
- Only `allocate` gives a region. `register_tenant` returns False for a tenant
  that comes with a region number or marked as active, and `add_region` refuses,
  with `ValueError`, to replace a region that a tenant holds or to add one that
  shares an address with another. A free or lost region can be replaced.
- `Hypervisor.preempt(victim_id, preemptor_id, cycle)` hands the victim's region
  to a preemptor that holds none, saves the victim's state, and moves the
  firewall rule with the region, so the victim can no longer reach those
  addresses. It returns None and changes nothing otherwise, also when the
  victim's `QoSPolicy.preemptible` is false or its region is too small for the
  preemptor.
- `remove_tenant` also drops the state saved at a preemption and every firewall
  rule of the tenant, also those outside the region it lost, so a later tenant
  with the same id cannot restore the state or use the rules.
- A saved or checkpointed state is sealed: `TenantState.compute_checksum` keeps a
  fingerprint of every field, and `MigrationEngine.restore` and
  `PreemptionManager.restore_preempted` refuse a state that changed since, at
  each attempt. Seal it again to accept a change. The checksum of
  `SecurityAuditLog` covers the details of each event too. Both are the first
  64 bits of a SHA-256 digest without a key: they show an accidental change,
  not one by somebody who can seal anew.
- The rule moves through `PreemptionManager.preempt(..., firewall=...)`: every
  victim rule that shares any address with the region is removed whole, and
  the preemptor gets one rule for the region. A victim rule that reaches across
  the region's edge loses its part outside the region too; such a rule already
  breaks `verify_isolation`, and removing it denies access rather than grants it.
- `verify_isolation(firewall, regions)` reports rules of two tenants that share
  an address and, against the region model, overlapping or empty regions and
  any rule that does not lie in a region its tenant holds.

## Capacity, metering and priority

- A region fits a tenant when it has at least the neurons and the synapses of
  the tenant's QoS (`HWRegion.fits`); allocation and migration both use it.
  `migrate` refuses a busy target, a target too small and the tenant's own
  region, before anything moves.
- `Hypervisor.migrate` moves a tenant again only after
  `HypervisorConfig.migration_cooldown_ns`, one second unless set otherwise. The
  reason is then `cooldown`. Zero allows every move.
- `admission_check(tenant, regions, existing_tenants)` says before the
  registration whether a tenant can be served. It refuses an id in use, least
  compute shares of more than the whole, a tenant that no free region fits, and
  one whose region a registered tenant without a region still needs.
- `BandwidthMeter.throughput` is spikes per cycle over `window_cycles`: the
  spikes of the samples after the window's base, over the cycles from the base
  to the last sample; 0.0 with one sample or no span. `throughput_mbps` and
  `exceeds_quota` take `bits_per_spike` and `clock_hz` from the caller; the
  units and the limit refuse a bool.
- `BandwidthMeter.record` refuses a cycle that is not later than the
  tenant's last, with `ValueError` and no change to the history: the window
  and the span run along increasing cycles. Because they increase, no later
  window reads a sample before the current window's base, so `record` drops
  those samples. A tenant's history stays within one window and its base, and
  every rate equals the whole history's. Set `window_cycles` before
  recording; enlarging it later cannot recover dropped samples.
- Under the priority policy, the realtime tenants share one half of the cycles
  equally. The others get equal shares of the rest, in priority order, and no
  more than the cycles divided by the number of tenants. With fewer than two
  cycles for each tenant, the last ones may get none.
- Round robin and earliest deadline first hand out turns of
  `time_quantum_cycles` from a queue that goes on from window to window. A turn
  that a window cuts short is finished in the next one. Tenants that come
  together line up as registered, or by `QoSPolicy.max_latency_us` under
  earliest deadline first; one that comes later joins at the end. Slots count
  from the first cycle of their window, and `Scheduler.current_cycle` holds the
  cycles of all windows so far.

::: sc_neurocore.hypervisor.hypervisor
