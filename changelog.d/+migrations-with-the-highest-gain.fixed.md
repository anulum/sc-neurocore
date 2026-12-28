<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`CorrelationLoadBalancer.recommend_migrations` weighs every possible move before it cuts the list to
`max_recommendations`. It stopped at the first ones that it found, so the move with the highest gain could be missing. A
neighbour that no partition holds is left out, as in the halo of a partition; it ended the call with a `KeyError`.
