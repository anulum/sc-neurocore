<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`SCNetwork.to_hardware`, `compile_network_to_fpga` and `build_scnir_from_neuron_graph` refuse an `online_learning` entry
whose name no weight stream of the graph has, and list the names there are. The entry was dropped without a word, so a
misspelt name gave hardware that never learns.
