<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The Rust engine computes the spike-sorting measures as the Python functions do. `py_amplitude_cutoff` estimates the
missing part from the smoothed histogram: with a fifth of 10,000 spikes cut off it gives 0.23 to 0.25 and not 0.1.
`py_nn_hit_rate` is the mean share of the neighbours and no longer asks for all of them, `py_snr` divides the height
from the lowest to the highest point by twice the noise, and an interval of just the refractory period is no violation
for `py_isi_violation_rate`. `py_presence_ratio` and `py_drift_metric` use the whole recording, a point alone in its
cluster has a silhouette of 0, and `py_d_prime` is infinite for clusters without spread. `isolation_distance` and
`l_ratio` refuse features that are not finite with a `ValueError`; the engine ended the call with a panic. Matrices
stored by columns are read by rows.
