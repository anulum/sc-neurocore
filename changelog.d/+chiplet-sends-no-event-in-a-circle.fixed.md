<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->
The dies of a generated chiplet package no longer send an event in a circle. Between links without any
latency two dies could each take the other for the next stop, and the event never arrived. Of several paths
with the lowest latency `simulate_timing` now returns one with the fewest links, and every die follows it.
Packages in which all links have the same latency are generated exactly as before.
