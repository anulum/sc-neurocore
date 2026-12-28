<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`quantize_delays`, `DelayLinear.delays_int` and `DelayLinear.to_nir_delay_array` refuse a delay that is NaN with a
`ValueError`. It became no delay, or the smallest 64-bit integer. `quantize_delays` clamps a delay above 64 bits to
`max_delay`, and refuses it without one; it returned 0.
