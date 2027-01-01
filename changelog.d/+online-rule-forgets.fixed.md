<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2027 Miroslav Šotek. All rights reserved.
© Code 2020–2027 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

A pair of spikes is forgotten by the bounded online rule. A trace lost its share by a right shift, which is zero below
`2 ** trace_decay_shift`, so every trace and the eligibility stopped at a small value, and a later reward went on
changing the weight for ever. Each step now takes at least one, in `OnlineO1Synapse`, in its Rust form and in the
circuit of `OnlineO1LearningEmitter`.
