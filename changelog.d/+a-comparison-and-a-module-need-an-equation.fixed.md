<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

A request without any equation is refused with `at least one equation is required`. `POST /api/precision` and
`/api/ir/cosim` answered HTTP 500 for an empty list, and `equation_to_fpga` and the routes that compile to RTL emitted
a module that computes nothing for texts of blanks and semicolons.
