<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`HetSynLayer` follows the neuron of the paper it names (HetSyn, arXiv:2508.11644): the potential is the sum of the
synaptic currents minus a reset current that decays. Before, the already filtered currents were added up once more in a
sum that never leaked, so one input spike of 0.4 made a neuron with the threshold 1 fire two steps later. `tau_reset` is
new, `v` holds the potentials, and `tau_mean` is now the mean of the time constants and no longer their median.
