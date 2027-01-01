# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Hypervisor tenant preemption

"""Capture victim state and hand a hardware region to a preempting tenant."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

from sc_neurocore.hypervisor.isolation import BitstreamFirewall, FirewallRule
from sc_neurocore.hypervisor.isolation_regions import revoke_tenant_range
from sc_neurocore.hypervisor.region import HWRegion
from sc_neurocore.hypervisor.tenant import Tenant, TenantState


@dataclass
class PreemptionEvent:
    """Record of a preemption event."""

    victim_id: str
    preemptor_id: str
    cycle: int
    state_saved: bool


class PreemptionManager:
    """Handles preemption with state checkpoint/restore."""

    def __init__(self) -> None:
        self.events: List[PreemptionEvent] = []
        self.saved_states: Dict[str, TenantState] = {}

    def preempt(
        self,
        victim: Tenant,
        preemptor: Tenant,
        region: HWRegion,
        cycle: int,
        *,
        firewall: Optional[BitstreamFirewall] = None,
    ) -> PreemptionEvent:
        """Preempt victim and give region to preemptor.

        Parameters
        ----------
        victim : Tenant
            The tenant that loses the region.
        preemptor : Tenant
            The tenant that receives it.
        region : HWRegion
            The region handed over.
        cycle : int
            Cycle recorded with the event.
        firewall : Optional[BitstreamFirewall], default=None
            When given, every rule of the victim that shares any address with the region is
            removed whole, and the preemptor gets one rule for the region, so the access rights
            move with the region. A victim rule that reaches across the region's edge therefore
            loses its part outside the region too; such a rule already breaks the isolation check.
            Without the firewall, the caller must update its firewall itself.

        Returns
        -------
        PreemptionEvent
            The recorded event; ``state_saved`` tells whether the victim's state was captured.
        """
        if firewall is not None:
            revoke_tenant_range(
                firewall, victim.tenant_id, region.axi_base_addr, region.axi_end_addr
            )
            firewall.add_rule(
                FirewallRule(preemptor.tenant_id, region.axi_base_addr, region.axi_size)
            )
        state_saved = False
        if victim.state is not None:
            victim.state.compute_checksum()
            self.saved_states[victim.tenant_id] = victim.state
            state_saved = True

        victim.active = False
        victim.region_id = None
        region.tenant_id = preemptor.tenant_id
        preemptor.region_id = region.region_id
        preemptor.active = True

        evt = PreemptionEvent(victim.tenant_id, preemptor.tenant_id, cycle, state_saved)
        self.events.append(evt)
        return evt

    def forget(self, tenant_id: str) -> None:
        """Drop the state saved for a tenant, so that no later tenant of the same id receives it."""
        self.saved_states.pop(tenant_id, None)

    def restore_preempted(self, tenant: Tenant) -> bool:
        """Restore a previously preempted tenant's state.

        Parameters
        ----------
        tenant : Tenant
            The tenant that lost its region.

        Returns
        -------
        bool
            Whether the tenant has its state back. It is False when nothing was
            saved, or when the saved state has changed since.
        """
        saved = self.saved_states.get(tenant.tenant_id)
        if saved is None or not saved.is_intact():
            return False
        tenant.state = self.saved_states.pop(tenant.tenant_id)
        return True
