<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`SpikeCurriculum` and `SpikeAugment` change the number of spikes by the factor they are given. In the first epoch of
the default schedule every step of every neuron held a spike, whatever the input was, and a `rate_scale` above 1 did
nothing. New spikes now go to neurons that fire, in proportion to their rate. `scale_rate` in
`sc_neurocore.augmentation.spike_augment` does this alone.
