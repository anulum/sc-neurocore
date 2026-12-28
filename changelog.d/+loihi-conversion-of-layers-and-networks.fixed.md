<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`SCtoLavaConverter` converts a `SpikingNet` and an `SCDenseLayer`; both failed. The weights keep their sign: every
weight of a `VectorizedSCLayer` below 0.5 became inhibitory. Threshold, leak, bias and reset come from the layer;
before, they were ignored. Noise, a reset voltage other than rest, convolutional networks, and weights that are not
finite or lie outside `[-1, 1]` are refused.
