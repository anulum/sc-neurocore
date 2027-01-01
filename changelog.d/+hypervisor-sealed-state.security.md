<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2027 Miroslav Šotek. All rights reserved.
© Code 2020–2027 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The hypervisor refuses a changed tenant state every time. `MigrationEngine.restore` sealed the changed state while it
refused it, so a second attempt accepted it, and `PreemptionManager.restore_preempted` did not check the saved state at
all. Both ask the new `TenantState.is_intact` now.

The checksums cover more. That of a tenant state tells apart which field holds an array and its type and shape, and it
no longer fails on a register or a time step above 32 bits. That of `SecurityAuditLog` covers the details of each
event, which it left out. Both have other values than before: seal a kept state again with `compute_checksum`.
