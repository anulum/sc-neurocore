<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`sc_popcount_packed_np`, `sc_scc_packed_np` and `sc_cordiv_packed_np` refuse real numbers with a `TypeError`. They cut
each number down to an integer and took its bits for the packed stream.
