<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`FaultInjector.inject` and `ResilienceBenchmark.run` take `noise_std`, the standard deviation of Gaussian noise. The
argument `ber`, a bit error rate, stood for it before; that call still works and gives a `DeprecationWarning`.
