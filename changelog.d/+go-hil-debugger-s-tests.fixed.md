<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The Go HIL debugger's tests pin two WebSocket hub boundaries: a client that stops reading cannot delay another
client, whose events keep arriving while the stalled client's overflow is dropped, and a request that fails the
upgrade leaves the active client count unchanged.
