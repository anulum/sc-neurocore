<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

In the source checkout `isi_violation_rate` counts no interval of just the refractory period; rounding made 8 % of
them violations. `snr` divides by twice the noise, as Kelly et al. (2007) write it. `silhouette_score` gives a lone
point 0 and not 1. `d_prime` is infinite for clusters without spread and was 0. `presence_ratio` cuts the whole
recording into `n_bins` equal parts. `amplitude_cutoff` follows the code of the Allen Institute: with half of the
spikes missing it gave 0.40 and gives 0.46.
