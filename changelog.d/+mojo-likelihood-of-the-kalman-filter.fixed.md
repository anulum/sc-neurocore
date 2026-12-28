<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The Mojo kernel of the Kalman filter takes its logarithm from the C library. The one of Mojo's own library is exact to
about 3e-9, and the log-likelihood adds one per observed value and step. Over 4,000 steps it was 2.6e-7 away from the
other backends, now it agrees with them within rounding. The filtered states and covariances never used the logarithm.
