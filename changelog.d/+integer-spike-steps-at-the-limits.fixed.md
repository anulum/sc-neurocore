<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2027 Miroslav Šotek. All rights reserved.
© Code 2020–2027 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — Integer changes in spike encoding
-->

`delta_encode` now detects changes across the full range of a 64-bit
integer and distinguishes a change of one above a large threshold.
Previously, subtraction could wrap and conversion to floating point
could turn a larger change into a tie.
