<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

A batch of `COBALIFNeuron`, `HodgkinHuxleyNeuron` or `MorrisLecarNeuron` that the Python backend refuses leaves the
neuron as it was before the call, as the compiled backends do. Before, it stopped in the middle of the batch.
`HodgkinHuxleyNeuron` answers a power that no float can hold with the `FloatingPointError` of every other refused
candidate, no longer with an `OverflowError`. Accepted runs give the same bits, and the replay packs of release 4.3.0 of
these models still replay.
