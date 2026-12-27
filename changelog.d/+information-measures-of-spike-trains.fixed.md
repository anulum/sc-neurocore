<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

In the source checkout the information measures follow their papers. `noise_entropy` compares the repeats of a
stimulus with each other; it measured the words inside each repeat and gave 3.8 bits for twenty equal repeats, which
have 0. `stimulus_specific_information` returns one value in bits per stimulus from the full counts and no longer a
single number made of mean counts. `kozachenko_leonenko_mi` gave infinity for spike counts, because many points share
a place. `time_rescaling_ks_test` looks at both sides of each step, where it saw a distance of 0.1 instead of 0.3;
with too few spikes it returns NaN.
