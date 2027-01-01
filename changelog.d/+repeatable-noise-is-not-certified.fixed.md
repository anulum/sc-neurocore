<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2027 Miroslav Šotek. All rights reserved.
© Code 2020–2027 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`DPCertificate` is never compliant for a run in which a client drew its noise from the generator of its number. Others
can draw the same noise and take it away. `FederatedRound.status()` reports it as `noise_repeatable`. Give each client
an `rng` of its own, as the page describes.
