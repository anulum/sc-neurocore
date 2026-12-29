<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->
The input encoders `EventBinning`, `PoissonRates` and `FirstSpikeLatency` declare the step length and `tau` as fractions,
however they were given. Before, `EventBinning(dt_ms=1, ...)` had another digest than its equal `EventBinning(dt_ms=1.0, ...)`,
and event training refused the declaration made from it because the digests differed.
