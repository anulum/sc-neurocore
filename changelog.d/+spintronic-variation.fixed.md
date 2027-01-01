<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2027 Miroslav Šotek. All rights reserved.
© Code 2020–2027 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

Spintronic arrays show their variations: a cell conducts in proportion to its area, so `read_weights` and
`monte_carlo_yield` depend on its size. The yield was always 1. Also: `mc_yield` of a mapping is `None` until an
analysis is made, `bit_error_rate` is a probability, the read bias costs a tenth of the former energy,
`AgingModel(endurance_limit)` reports a worn device, `write_verify` writes negative weights and weights above 2, and
`retention_failure` tells whether a device keeps its state for `retention_years`.
