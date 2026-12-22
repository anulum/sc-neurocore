<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`FederatedRound.run` checks each update against the commitment of its client before it aggregates, and raises
`ValueError` naming the clients whose update does not match. The commitments were collected and never checked,
and the nonce needed for the check was thrown away; `FederatedClient.nonce` now keeps it.
