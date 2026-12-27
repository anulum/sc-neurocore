<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

In the source checkout the distances between spike trains follow the papers they name, in Python and in the crate
`spike_stats_core`. `isi_distance` compared the first interval of one train with the first of the other, and not the
intervals around the same time. `spike_distance` compared how far a time is from the next spikes: two trains with
shifted spikes could have the distance 0, and a spike at the start of the recording gave numbers like 1e29.
`spike_sync` gives 1 for two silent trains and takes the recording as the interval of a single spike. The profiles no
longer cut the trains into bins first, so their mean is the distance. `adaptive_spike_distance` takes a `threshold` in
place of the invented `cost`, `hunter_milton_similarity` the time constant `tau` in place of `dt_max`,
`van_rossum_distance` counts the part after the last step, and `schreiber_similarity` lies between 0 and 1. Spike
times that are not finite, a recording without a length and an unknown metric are refused.
