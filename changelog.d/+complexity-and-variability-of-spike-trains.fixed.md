<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

In the source checkout and in the crate `spike_stats_core`, `lempel_ziv_complexity` looks for a copy at every earlier
place and is near 1 for a random train; it compared with the start only and gave 13. `sample_entropy` counts both
lengths over the same stretches: an alternating series has 0 and not 0.69, and a match that never lasts gives infinity
and not 69. `lvr` takes the refractoriness of 5 ms of its paper instead of 2 ms. `optimal_bin_width` uses whole bins
inside the recording only; for a rate with a period of 1 s it gave 29 s and now 0.15 s. `isi_entropy` and
`complexity_pdf` no longer divide equal intervals between two bins.
