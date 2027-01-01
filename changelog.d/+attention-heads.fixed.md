<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2027 Miroslav Šotek. All rights reserved.
© Code 2020–2027 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`SpikeDrivenAttention`: every head attends with its own part of the projections. `num_heads` only changed the scale
before. A number of heads that does not divide `embed_dim` and a run without a timestep are refused, and spikes of an
integer type are accepted.
