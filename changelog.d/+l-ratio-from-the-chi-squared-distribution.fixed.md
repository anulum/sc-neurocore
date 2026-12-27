<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`l_ratio` of the source checkout and `l_ratio` of the Rust engine add the probabilities of the chi-squared
distribution, as Schmitzer-Torbert et al. (2005) define the measure. They added `exp((d - D^2) / 2)`, limited to 1,
for `d` features and the distance `D`. For noise with the distribution of the cluster and one feature the measure was
0.87 instead of 0.5. The Julia, Go and Mojo code follows.
