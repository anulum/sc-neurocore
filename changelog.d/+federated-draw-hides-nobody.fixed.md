<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The descriptions of `poisson_subsample` and `amplified_epsilon` no longer say that drawing clients makes a round of
`FederatedRound` more private. The draw follows from the number of the round, so it can be repeated by anybody who
knows the number, and an empty draw takes the first client. The accountant never counted such a gain.
