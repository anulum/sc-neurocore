<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

A commitment to an array covers its data type and its shape. `ZKPVerifier` and the federated `CommitmentScheme`
hashed the bytes only, so the same bytes could be opened as another type with other values, and a byte could move from
the nonce into the data. Commitments made by earlier versions are not accepted; make them again.
