<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`TemporalAccumulatedBN` normalises a step with the mean and the variance of all inputs up to it, as Jiang et al.
describe. Before, it added up the means of the inputs and subtracted the growing sum, so that with a steady input its
output ran away. Each step has its own scale, shift, factor and running values: `gammas`, `betas`, `scales`,
`running_means` and `running_vars` take the place of `gamma`, `beta`, `running_mean` and `running_var`, and `T` sets
their number.
