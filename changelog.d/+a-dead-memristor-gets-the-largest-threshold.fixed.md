<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The thresholds that make up for the spread of memristors stay at their bound of 65535. A device with a very small
conductance, such as 1e-12 S in place of 1e-4 S, got the threshold 0, because the wanted value was turned into a 32-bit
integer before it was limited. `SCAbsorbEncoder.compute_adjusted_thresholds`, `CompensationLUT.build` and
`VariabilityInjector.quantize_weights` refuse a weight or a conductance that is NaN with a `ValueError`; they made up a
number for it.
