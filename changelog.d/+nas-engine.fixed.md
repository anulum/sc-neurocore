<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`EvolutionaryNAS` and `run_nas` return only networks that keep the budget and the least accuracy of the objective.
With 3,000 LUTs and no DSP block, the search returned 21 copies of one network of 43,545 LUTs; it now returns 13
different ones within the limits. New layers keep the shortest and the longest bitstream of the objective,
`min_accuracy` is read, no network is evaluated twice, and the selection is the one of NSGA-II. A population above
20 no longer gives another result when the Rust engine is installed. `pareto_front` compares the values it is asked
for. `SurrogateSCOptimizer` takes `decorrelators` and `modes`: without them it could choose a layer that the search
cannot describe, and the search ended with an error.
