<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`relaxed_sc_multiply`, `relaxed_sc_linear` and `stochastic_backprop_joint_objective` keep a correlated product within
the limits of its two rates; 0.9 × 0.3 with correlation 0.8 gave 0.38, more than the smaller rate. The gradient at
the ends of the range points where the product goes inside it; it could have the opposite sign.
