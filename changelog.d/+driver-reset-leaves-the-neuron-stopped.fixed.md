<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`reset()` of the generated Python, C and RISC-V drivers leaves the neuron stopped; `enable()` starts it. It used
to start the neuron before its parameters were written. Code that relied on the start must call `enable()`.
The RISC-V header accepts access functions of the board as `MMIO_WR` and `MMIO_RD`.
