<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The dependency audits and the measurements of the Rust and Go documentation no
longer stop a command after a fixed number of seconds. The limit follows the load
of the machine, starts at the former value and never exceeds four hours, so a
slow disk or a busy processor does not fail a check in which nothing is wrong.
The receipt of each audit command names the limit it ran under.
