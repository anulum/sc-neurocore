<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->
The reports on a chiplet package describe the package that is generated. `estimate_congestion` charges every
link that an event passes, at the clock of its source die; it charged only a direct link and took 200 MHz for
every die. `compute_cdc_configs` returns the FIFO depth and the two synchroniser stages of the bridge; it
reported three stages for dies on different clocks and a depth for 200 MHz. The reports refuse two links from
one die to the same other die, and the estimate refuses a table of an unknown die and an unreachable
destination, as the generator already did.
