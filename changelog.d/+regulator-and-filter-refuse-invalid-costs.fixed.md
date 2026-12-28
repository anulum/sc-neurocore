<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`SpikingLQR` refuses a cost `R` that rewards an input. Before, it returned a gain for such a cost although no gain is
the best one. `SpikingKalmanFilter.update` refuses a measurement whose covariance is not positive definite, such as one
with negative noise, and keeps its estimate. Both now solve with a Cholesky factor; valid systems get the same gains up
to rounding.
