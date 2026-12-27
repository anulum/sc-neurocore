<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The distances between spike trains in the Rust engine follow the papers they name and equal the Python functions.
`py_isi_distance` compared the first interval of one train with the first of the other: a train that was silent in the
first half had the distance 0 to one that was not. `py_spike_distance` did not use the distance between the two
trains. `py_spike_sync` gives 1 for two silent trains, and `py_earth_movers_distance` leaves out spikes before the
recording. `py_adaptive_spike_distance` takes a `threshold` in place of `cost`, and `py_hunter_milton_similarity` the
time constant `tau` in place of `dt_max`. Input that the Python functions refuse, such as a time that is not finite or
an unknown metric, raises the same `ValueError`; an array with gaps in memory raises one in place of a panic.
