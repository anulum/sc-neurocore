<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

Studio retains an unconfirmed worker cleanup when Linux process inspection
fails, including when the supervisor runs out of file descriptors. The
cleanup report counts possible survivors, including members with unreadable
thread state. It uses `null` for an unknown count and zero for confirmed cleanup.
