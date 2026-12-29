<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

A circuit from a NIR graph with more than 64 neurons in which every neuron reads only its bias stayed silent in a
simulator, because the block that adds up the inputs waited for a signal and had none. A sum without a spike is a wire
now, and the circuit spikes like the graph. Compile and simulate such a network again.
