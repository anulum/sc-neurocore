<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The RTL compile and the comparison with fixed-point words give the reason for five more refused expressions: a
function that the bit-true kernel lacks, `.real` and `.imag`, a mean of `poisson()` that is not a constant or lies
outside 0 to 100, a parameter named like a called function, and a comparison used as a number in a format that cannot
hold 1.0. The routes answered `Invalid input` for them, and the compile route admitted a job that failed without a
reason.
