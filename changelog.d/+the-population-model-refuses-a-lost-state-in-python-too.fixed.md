<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`simulate` of the exact quadratic integrate-and-fire population (`ErmentroutKopellPopulation`) raises a
`FloatingPointError` on the Python backend too when a term of a step leaves the range of floating-point numbers. It
ended with an `OverflowError` or a `ZeroDivisionError` there, while the other four backends raised the
`FloatingPointError`.
