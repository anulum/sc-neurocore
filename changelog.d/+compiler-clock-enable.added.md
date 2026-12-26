<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`compile_to_verilog(..., clock_enable=True)` gives a standalone neuron module the input `en` beside `rst_n`. A clock
without it changes no register, so the outputs of a step stay until the next one.
