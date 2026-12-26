<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The Julia entry points of the Wong-Wang, Jansen–Rit, Wilson-Cowan, Montbrió–Pazó–Roxin, resonate-and-fire and RK4 neuron
models stand in one module per model below `sc_neurocore.accel.julia.neurons`; the names of the package stay the same. A
host without `juliacall` is told to install the `julia` extra, and a missing source is named with its folder, in the
same words as by the other Julia kernels. The benchmark records of the alpha and of the adaptive-threshold model name
the Julia module that holds their code instead of the package file. The coverage gate measures the package.
