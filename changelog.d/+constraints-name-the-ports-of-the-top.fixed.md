<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`generate_constraints` takes the Verilog source of the top module as `verilog` and gives every port of
its header a delay. The text used to name `rst`, `I_t`, `en` and `spike_out` for every top, ports that a
bus wrapper or a neuron without control ports does not have, so a tool refused those lines. SDC text now
names `en` too. An unknown `format` raises `ValueError` instead of giving SDC text, and so does a
frequency that is not a finite number above zero. The deployment, RISC-V and compiler pages call the
function with arguments that it takes.
