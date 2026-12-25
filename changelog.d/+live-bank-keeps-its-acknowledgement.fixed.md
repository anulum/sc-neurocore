<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The generated live parameter bank keeps `update_ack`, `applied` and `rollback_ack` in its status register until
the control register is written again. They lasted for one clock, so a host that wrote a request and then read the
status never saw them.
