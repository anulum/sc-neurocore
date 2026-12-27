<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

In the source checkout the measures of directed influence work on spike counts without their mean. With it, two
independent trains seemed to drive each other: the partial directed coherence and the transfer function of independent
Poisson counts were 0.66 at zero frequency. `spectral_granger_causality` fits a model of its own to every pair and takes
only the part of the source noise that the target noise does not hold; its mean over the frequencies now equals
`pairwise_granger_causality`. A model with as many coefficients as bins gives 0 and not a perfect cause.
