<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`hdl/sc_block_floating_dense.v` shifts a negative product down with its sign. With an exponent code below the bias
it filled the word with zeros, and the output of the channel stood at its positive limit. This circuit and
`hdl/sc_mixed_precision_dense.v` now report the magnitude of a negative product in `abs_bounds_q1616`; each such
product raised the bound by two to the width of the product, and `hdl/sc_precision_envelope_guard.v` reported a
violation for a safe channel.
