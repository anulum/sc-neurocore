<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2027 Miroslav Šotek. All rights reserved.
© Code 2020–2027 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->
The AER wrapper of `AEREmitter` and `VerilogGenerator.emit_async_aer` sends every neuron whose spike starts. Before,
only the lowest index of neurons that spiked together was sent and the others were lost; of five spikes in two groups,
two arrived. A new request waits until the receiver has taken back its acknowledgement, as the four phases demand.
