<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

Three spike measures answer at their limits as they say. `response_onset` took a value just at the limit for an onset
or not, by rounding: with ten spikes in a baseline of a hundred steps, 897 of 1000 trains had one.
`first_spike_latency` of an empty train is NaN and no longer an error of NumPy, and `waveform_width` of a waveform
with a sample that is not a number is NaN and no longer 0.
