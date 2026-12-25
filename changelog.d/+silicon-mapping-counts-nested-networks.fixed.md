<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The silicon mapping report and the Loihi 2 and SpiNNaker2 packages count the nodes of a nested network, which counted
as nothing, and take a `nir.NIRGraph` or a mapping of its nodes that was not parsed first, for which they reported no
neuron, input or output.
The summary has a new field `estimated_model_neurons` with the neurons alone; `estimated_neurons` still counts every
lane, inputs and outputs included. A size that is not a whole number from zero on is refused with the name of the
node; 2.7 neurons became 2 and -3 became 0. The first report of a network with a feedback loop leaves out neither the
edge that closes the loop nor its unit delay, which only the second report had.
