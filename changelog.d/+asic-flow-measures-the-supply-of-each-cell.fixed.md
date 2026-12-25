<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`IRDropGenerator` writes a script that OpenROAD runs to its end. It measures the voltage between supply and ground at
every cell of the routed layout, and it fails when a cell has none or less than `minimum_supply_v`. The former script
ended with a command that OpenROAD does not have, and it judged nothing. A toggle rate that is negative or not finite is
refused, and so is a design with other than one supply and one ground net.
