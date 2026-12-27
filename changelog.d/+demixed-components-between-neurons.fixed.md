<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`demixed_pca` finds directions between the neurons, as Kobak et al. (2016) define them. It averaged over the neurons
first, so two neurons that answer to opposite conditions had no component. The projections have the shape (components,
conditions, bins) and had (conditions, components); the conditions need the same neurons. In the Rust engine
`py_demixed_components` takes an array of neurons by conditions by bins. `factor_analysis` counts the posterior
covariance of the factors once in each step and not once per factor. For six neurons with a shared variance of 1 and a
noise of 0.5 it gave 0.43 and 0.62 with two factors and gives 1.0 and 0.5. The Rust, Julia, Go and Mojo code follows.
This concerns the source checkout and the Rust engine.
