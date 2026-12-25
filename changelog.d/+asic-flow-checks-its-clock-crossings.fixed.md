<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`CDCCheckGenerator` of the ASIC flow writes a script that runs in OpenSTA and judges every register input and every
clock switch that another clock reaches: a glitch-free source, two registers behind it, a safe end of a reset, and
synchronised bits that meet again, also several registers later. The former script called commands that no open tool
has. The new arguments `pdk`, `gray_coded`, `held` and `independent` name the cells and what the design guarantees;
`CDCCheckGenerator.evaluate_report` reads the result.
