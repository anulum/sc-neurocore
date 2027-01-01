<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2027 Miroslav Šotek. All rights reserved.
© Code 2020–2027 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`admission_check` of the hypervisor looks at the tenants that are already registered: it refuses an id in use, least
compute shares of more than the whole, and a region that a waiting tenant needs. It also compares the synapses, so a
tenant that it admits can be given a region. `migration_cooldown_ns` keeps a tenant in its region for the set time
after a migration, one second by default; it had no effect before.
