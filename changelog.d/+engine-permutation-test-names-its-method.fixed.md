<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The text of `significance_bootstrap` in the Rust engine says what it does: it is a permutation test and not a
bootstrap. It draws its mixtures with the generator of the other surrogate functions, so the p-value of a given seed
changes within its scatter.
