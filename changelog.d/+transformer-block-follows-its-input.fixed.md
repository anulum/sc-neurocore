<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`sc_neurocore.transformers.StochasticTransformerBlock` limited the sums of its feed-forward part to 1. With
eight channels every hidden value was at that limit, so the output hardly depended on the input, and it lay
near 8 although the next block expects values in [0, 1]. The sums are divided by the number of their inputs
now, so an input in [0, 1] gives an output in [0, 1]. The values differ from those of earlier releases.
