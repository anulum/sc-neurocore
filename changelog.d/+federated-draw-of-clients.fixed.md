<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->
`FederatedRound` can draw its clients with a generator of the caller (`rng`). Without one the draw still follows from the
number of the round, which anybody can repeat. An empty draw stays empty: it took the first client, who was therefore in
more rounds than the others. A round without clients counts, costs no privacy and returns zeros. A sampling rate that is
not above 0 and at most 1 is refused, and so are two clients of one `client_id`: they released two updates, and the
budget charged one.
