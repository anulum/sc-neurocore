<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The plots of `sc_neurocore.viz` show what was recorded. `instantaneous_rate_plot` failed for recordings shorter than
its kernel, 161 steps by default. `population_activity` counted the steps after the last whole bin in the bin before.
`voltage_trace` and `phase_portrait` took the number of a neuron for the column of a monitor that recorded chosen
neurons only, so neuron 5 was drawn as N0; a neuron that was not recorded is refused. Rates and spectra cover all
observed steps and not only those up to the last spike, `weight_matrix` adds several synapses between two neurons,
`network_graph` draws a projection onto the same population, and widths that are not above zero are refused.
