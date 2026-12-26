<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`EVSEngine` computes the power of a frequency band as the mean square of the signal in it. It took the mean
over the frequencies before: the band dominance was no share of the total, and after a baseline of one second
the same signal counted as a full increase. A constant offset of the signal counts in no band, the score does
not depend on the unit of the voltage, and after fewer than 32 baseline samples no signal counts as an
increase. Record the baseline powers that a `UserProfile` stores once more.
