<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->
A `JaxSCDenseLayer` without a seed draws its own weights and noise. Every such layer got the seed 42, so two layers of a
network had equal weights and equal noise. The numbers for a given seed do not change; code that relied on the fixed
numbers passes `seed=42`.
