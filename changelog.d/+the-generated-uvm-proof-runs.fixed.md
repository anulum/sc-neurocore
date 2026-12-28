<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The proof job in a generated UVM bundle runs. It read the UVM testbench, which Yosys cannot, and never the properties.
The properties now hold for a reset value other than 0, an active-high reset is driven at 1, and the bundle holds the file
list that its Makefile starts the simulator with.
