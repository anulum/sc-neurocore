<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`generate_equivalence_sketch` counts one least significant bit for each operation, because the circuit truncates; it
counted half of one. Its assertion templates are valid SystemVerilog: the bars of an absolute value were none. Their
bound is one bit wider than the compared words, so the two ends of the range do not pass for equal words of 32 bits or
more. The last step no longer claims that the circuit matches the equations; it names the estimate and asks for a proof
or a co-simulation.
