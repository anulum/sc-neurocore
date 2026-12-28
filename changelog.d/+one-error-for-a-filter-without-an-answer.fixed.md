<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`KalmanFilter.filter` ends with the same error on every backend when a model has no finite answer: `LinAlgError` for
an innovation covariance that is not positive definite, `ValueError` for moments beyond the range of `float64`. Before,
only the Python path did so. The Rust, Go and Mojo kernels ended with a `RuntimeError` about invalid moments and Julia
with an error of its own, so the error of `backend="auto"` depended on the host.
