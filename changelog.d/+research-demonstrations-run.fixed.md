<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`sc_neurocore.experiments.deep_research_demo` ended with an error in its heat solver, and
`l7_symbolic_coupling` could not be imported without another repository. Both run now: the heat spreads from
the middle of the bar, and the coupling uses the package's own symbolic layer, whose six indices lie between
0 and 1, so `FEATURE_SCALE_MAP` is deprecated. `quantum_neuromorphic_demo` shows equal spins where it said so
before. All three return their results.
