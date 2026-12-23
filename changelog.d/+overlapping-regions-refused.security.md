<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

A hardware region that shares an address with another region is refused when it is added to the hypervisor. It was
accepted and only reported by the isolation check, so two tenants could each hold one of the two and reach each other's
memory.
