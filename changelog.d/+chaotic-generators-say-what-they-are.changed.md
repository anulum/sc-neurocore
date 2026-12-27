<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`ChaoticRNG` and `TentMapRNG` of the source checkout refuse parameters with which their sequence dies or has no
density for a bitstream: a start on a fixed point, `r` of 3.57 or less, `mu = 2`, and a bitstream away from `r = 4`.
`random_vectorized` draws separate starts; it had started its sequences one step apart, so neighbouring values were
the map of one another. The page no longer calls the bits nearly independent: two neighbours are both 1 with `p / 2`
and not `p²`.
