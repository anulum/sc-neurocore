<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

An equation finds a parameter, constant, state or reset typed with a character that Python reads as another letter.
The micro sign of most keyboards (`µ`, U+00B5) is read as the Greek mu, so `dv/dt = (-v + I) / µ` with the parameter
`µ` was refused for an unavailable symbol; it now runs, in the library and in the Studio, nullclines included.
`EquationNeuron` keeps such a name in the spelling that the expression reads, and refuses two names of one mapping
that an expression cannot tell apart. A run reports its parameters, its start values and its state layout under the
spelling that was read.
