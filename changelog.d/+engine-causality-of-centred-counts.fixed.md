<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The Rust engine computes Granger causality, partial directed coherence and the directed transfer function as the
Python functions do. It kept the mean of the spike counts, so independent trains seemed to drive each other: the
directed transfer function of independent Poisson counts was 0.57 where it is 0.02. `py_spectral_granger_causality`
fits a model of its own to every pair and takes only the part of the source noise that the target noise does not hold.
The frequencies now include half a cycle per bin. A model with as many coefficients as bins gives 0; it gave a
causality of 39 for 18 bins. A train is no cause of itself: with counts up to 200 the causality was -4.6 and is 0. No
trains, trains with different numbers of bins and an order, a bin size or a number of frequencies of 0 raise the
`ValueError` of the Python functions.
