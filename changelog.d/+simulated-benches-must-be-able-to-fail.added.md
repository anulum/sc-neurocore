<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The pre-commit hook `simulation-fault-verdict` refuses a test bench that ends a failed check with `$finish(n)`. Icarus
Verilog returns success for it whatever `n` is, so such a bench passes on a broken circuit. `$fatal` ends the
simulation with an error.
