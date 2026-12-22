<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The opt-in v2 compiler lowers `exp`, `sin` and `cos` at signed widths from 33
to 64 bits using shared 128-bit arithmetic. Q32.32 traces cover
AdaptiveThresholdIF, Lapicque and ResonateAndFire at their original operating
points. Brunel–Wang retains its Q16.16 format. Explicit and default `lut-v1`
compilation remain available.
