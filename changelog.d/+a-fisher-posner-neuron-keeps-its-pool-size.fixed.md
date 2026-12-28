<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`HybridFisherPosnerLIFNeuron` uses a spin pool of the size it asks for. Before, the first neuron of the process set the
size for all others. `reset()` returns the resource to `atp_initial` and not to 1, and `spin_pool` gives the shared pool.
