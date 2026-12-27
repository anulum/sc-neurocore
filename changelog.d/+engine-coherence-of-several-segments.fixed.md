<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

In the Rust engine the coherence of two spike trains, and of spikes with the local field potential, is averaged over
segments. It came from one segment and was 1 at every frequency for any two signals. `py_spike_train_coherence` and
`py_spike_field_coherence` take the length of a `segment`; without it there are eight.
