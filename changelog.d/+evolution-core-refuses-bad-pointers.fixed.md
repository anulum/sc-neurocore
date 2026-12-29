<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The three C functions of `evo_substrate_core` look at their pointers and their length before they read. For a null or
misaligned pointer, or a length beyond the address space, `genomic_distance_ffi` returns NaN, and `crossover_uniform_ffi`
and `point_mutation_ffi` leave their output as it is. `py_population_diversity` refuses a matrix that is stored by
columns, which it read as another matrix before.
