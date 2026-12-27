<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`adaptive_length` says when `max_length` bits cannot keep the error that is asked for: it still returns `max_length`,
with a `RuntimeWarning` that names the error which so many bits keep. Before, an `epsilon` of 0.001 got 65,536 bits
without a word where 2,097,152 are needed, and notebook 14 printed such lengths as sufficient. An `epsilon` whose square
is too small for a float no longer ends in an error of the arithmetic. The page of the stochastic divider says how much
longer its streams have to be.
