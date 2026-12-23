<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The hypervisor keeps the state that a preemption saved for a tenant, and the tenant's firewall rules, only as long as
the tenant is registered. A later tenant with the same id could restore the state of the former one, and it could reach
the addresses of rules that the former one kept after it had lost its region.
