<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`FaultResilienceSuite` now flips a bit for `WEIGHT_BIT_FLIP`: one of the bits of the stored number, each with the same
chance. It used to change the sign and nothing else. `STUCK_AT_ONE` writes the largest number that the memory can hold;
it used to write 1.0 into weights of every size. The new arguments `bits` and `largest` describe the memory; pass
`largest=1.0` for weights that are probabilities.

`sweep` and `full_audit` have a new argument `seeds` to repeat every experiment, `FaultResult` names its seed, and
`degradation_curve` gives one point for each rate, the mean over layers and seeds. `FaultModel` has a new field
`strength` for the size of noise and bias, and refuses a rate outside 0 to 1. Integer weights are damaged as floating
point numbers.
