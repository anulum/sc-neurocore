<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

A name that generated hardware cannot carry is refused with the rule it breaks. A state called `θ` or `end` runs in a
simulation, but `POST /api/precision` answered only "Invalid input" and `POST /api/compile` a failed job without a
reason. Both now answer HTTP 422 with the name and the rule: 1 to 64 ASCII letters, digits and underscores, no digit
first, no reserved word of Verilog. `sanitize_ident` raises the new `HardwareNameRefused`, a `ValueError`, whose
message ends with that rule and quotes at most 80 characters of the name.
