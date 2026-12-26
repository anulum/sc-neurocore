<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`JuliaFusionSolver.run_dynamics(steps)` times `steps` solves of each case. The script ignored the number and always
timed 100, so a run with `steps=1` took as long as one with `steps=1000`. A number below 1 is a `ValueError` before
Julia starts, and a number with a fraction such as `10.0` a `TypeError`. Started without an argument, the script times
100 solves as before.
