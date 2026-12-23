<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The AER router with `PRIORITY_ENABLED=1` hands every packet over exactly once when its receiver
stalls. Before, a stall made it lose packets and repeat others, because the output registers took
the next packet while the receiver still refused the one before. `busy` now stays high until the last
packet is taken, `critical_deadline_violation` also covers a packet waiting on the output, and
`dropped_event` no longer latches when the router only waits for a free place in the queue. The
default, `PRIORITY_ENABLED=0`, was not affected.
