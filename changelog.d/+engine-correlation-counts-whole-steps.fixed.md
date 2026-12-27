<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The correlation functions of the Rust engine equal the Python functions. `py_event_synchronization`,
`py_spike_time_tiling_coefficient` and `py_coincidence_index` count distances in whole steps, and the limit itself
counts; rounding decided about a pair at the limit. `py_coincidence_index` is the correlation index of Joris et al., 1
for as many pairs as by chance: one pair in 100 steps gives 20 and gave 1. The tiling coefficient is 1 where the tiles
cover the recording; it was 0. `py_cross_correlation` and `py_autocorrelation_time` count 0.3 ms as three steps of
0.1 ms, the second includes the longest lag, and the first gives 0 at a lag longer than the trains; that ended in a
panic. `py_pairwise_correlation` gives NaN for a train that does not vary; it gave 0, and 1 on the diagonal.
`py_covariance_matrix` and `py_spike_count_covariance` refuse trains with fewer than two bins, for which they gave 0.
Input that the Python functions refuse raises the same `ValueError`.
