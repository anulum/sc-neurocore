<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

Bits are checked before they are converted. `FaultInjectionResilienceMode`, `GracefulDegradationPolicy`,
`SecretShare.split`, `SpikeRegister.write_bits`, `sc_divide` and `RacetrackShiftRegister` refuse an array that holds
something else than zeros and ones with a `ValueError`. They converted it first, so that 256 and 0.9 counted as 0, or
kept a 2 as it was.
