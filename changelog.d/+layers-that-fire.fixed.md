<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The residual blocks and the spiking graph layers now fire with their default settings, and compute what their
descriptions say. Before, neurons at the default threshold of 1.0 averaged an input of zeros and ones, so
`DeepSNNStack(..., "ms")` and `SpikeGNNLayer` always answered with zeros.

- `MembraneShortcutBlock` is now the block of MS-ResNet (Hu et al.): neurons at the beginning of the branch and none
  behind the sum. It returns the summed input for the next neurons, which are numbers and not spikes, and starts a
  potential again at zero after a spike.
- `SpikeGraphConv` sends spikes for the features of a node and applies the weights to the spikes that arrive. Before,
  it applied the weights to the mean of the features and limited the result to 0 to 1.
- `DeepSNNStack.depth` counts one weight matrix for each `sew` block instead of two, and an unknown `block_type` is
  refused; it gave a `sew` stack.
