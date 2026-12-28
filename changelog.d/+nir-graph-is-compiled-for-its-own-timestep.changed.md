<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->


`sc_neurocore.studio.nir_compile.compile_nir_graph` compiles a graph for the timestep that it records when `dt` is
not given. It took one time unit, so a graph that states another timestep could not be compiled without `dt`.
