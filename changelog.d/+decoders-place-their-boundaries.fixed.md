<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`linear_discriminant_decode` of the source checkout and `py_linear_discriminant_decode` of the Rust engine place the
boundary between two classes of the same size at the midpoint of their means, and move it away from the larger class.
The score had no constant term: for the classes 1, 2, 3 and 7, 8, 9 the point 2 was decoded as the second class.
Features whose common covariance cannot be inverted raise a `ValueError`; the engine gave the larger class.
`population_vector_decode` takes the `baseline` count of every neuron: counts of 15 and 10 over baselines of 10, at 0
and 90 degrees, point to 0 and not to 33.7 degrees. The tuning tables of `bayesian_decode` and
`maximum_likelihood_decode` hold expected counts, not rates, and the texts say so. Input whose sizes do not fit
together is refused. The engine takes the first of equally probable stimuli, as Python does. `naive_bayes_decode`
returns 0 without training points.
