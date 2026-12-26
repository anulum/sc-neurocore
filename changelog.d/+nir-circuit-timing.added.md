<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`NetworkCompilationResult.timing` says how many steps `spike_bus` comes behind the input and names every loop that
cannot keep up with the graph, with the steps it is late. The header of the circuit, the warnings, the Studio's answer
and `circuit_timing.json` of `sc-neurocore compile-nir` say the same. `NeuronGraph.timing` chooses the meaning of a
connection without a delay for a graph of your own; `"registered"` stays the default.
