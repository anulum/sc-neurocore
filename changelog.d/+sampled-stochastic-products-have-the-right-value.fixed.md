<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

Sampled stochastic products of the training estimators have the right value for every source. `halton` read one
sequence for both operands, so 0.5 × 0.5 gave 0 or 0.5; it now uses base 2 for the input and base 3 for the weight.
`lfsr` ran the 16-bit register for the 32-bit polynomial. `sampled_sc_multiply` ignored `correlation`, and `sobol`
failed on operands that broadcast.
