<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`parse_module_interface` reads a port range with a division, such as `[DATA_WIDTH/8-1:0]`. It refused the
header of the AXI4-Lite wrapper that `generate_bus_wrapper` writes, so no equivalence miter could be built
for it.
