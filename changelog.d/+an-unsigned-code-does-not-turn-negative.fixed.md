<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`PrecisionTrapReport` and `PrecisionEnvelopeReport` check output codes before they store them as signed 64-bit numbers.
An unsigned code such as 2**64 - 1 became -1 and passed the check of the range.
