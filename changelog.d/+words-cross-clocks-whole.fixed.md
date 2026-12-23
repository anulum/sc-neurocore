<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`generate_cdc_synchroniser` writes a safe crossing. It used to send the bits of a word through separate synchronisers,
so the reading clock could see a value that never existed, and it left out the register in the source clock. With
`crossing="handshake"` the module now holds a word until the other clock has taken it, which also suits a spike of one
cycle; `crossing="gray_coded"` states that one bit changes at a time. The deployment guide recommended the unsafe form
for a membrane voltage and is corrected.
