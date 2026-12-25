<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The timing step of the ASIC flow measures setup and hold on the routed netlist with its wires and fails unless both are
met at every endpoint. The former script read a constraints file that the bundle does not write, and the constraints
held a command that OpenSTA refuses. The release of the reset is timed: it was cut from the analysis.
`DesignParams.reset_release_ns` states when it happens. `MultiCornerAnalysis.worst_slack` refuses an empty analysis,
which it called a slack of zero, and `SignoffGenerator.evaluate_timing` refuses a negative total.
