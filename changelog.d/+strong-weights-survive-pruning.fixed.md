<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`prune_stochastic` replaces a weight near 1 by 1 instead of 0. Every weight whose bitstream is almost all ones, and
every weight of magnitude 1 or more, was set to zero, although such a weight contributes most to the sum of a layer.
The weight now becomes the nearer constant with its sign. The report counts the zeros as pruned and the new field
`constant_params` counts the weights set to 1 or -1. Tutorial 44 is written again around a network that is trained,
pruned and rounded on the page, with the accuracy measured after every step.
