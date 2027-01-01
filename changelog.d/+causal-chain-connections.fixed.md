<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2027 Miroslav Šotek. All rights reserved.
© Code 2020–2027 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`causal_chain` follows the connections of a traced network and their delays, and lists the spikes that reached a neuron.
It listed every earlier spike of the whole network. `SpikeTracer` records the connections in
`ExecutionTrace.connections`, and `Projection.active_connections` returns them. A trace without them gives what it gave
before.
