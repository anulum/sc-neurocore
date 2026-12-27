<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

In the source checkout `coincidence_index` is 1 for independent trains, as the correlation index of Joris et al. is.
It counted spikes instead of pairs and gave 0 for chance. `joint_psth` takes trials by steps and returns the
covariance from trial to trial; with one train per neuron it multiplied two courses in time and called the product a
covariance. `event_synchronization`, `spike_time_tiling_coefficient` and `coincidence_index` count their window in
whole steps: two spikes exactly 5 ms apart counted as synchronous at 73 of 300 places in a recording, now at all. A
tiling term is 1 where the windows cover the whole recording, and `covariance_matrix` divides by the number of bins
minus 1 for one train too.
