<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

Equation and reset texts are read whole or refused. `from_equations` and the Studio left parts of a text out without a
word, and another model ran: a term on a second line (`dv/dt = -v` with `+ I` below it), a reset such as `w += 1` or
`v -> 0`, reset rules on separate lines, and the first of two equations or resets for one variable. A parameter named
as a state variable or as the input current `I` had no effect, a parameter `v_reset_val` was overwritten by the reset
value of `v`, and a reset could assign a name that is no state. Each of these is now an `EquationRefusal` that names
the text or the name to change; the command line refused most of them before.
