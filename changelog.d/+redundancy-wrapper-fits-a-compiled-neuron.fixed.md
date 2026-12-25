<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`sc_neurocore.compiler.intelligence.generate_tmr_wrapper` connects the ports that a neuron compiled with
`control_ports=True` has; it named `<state>_next`, so the design did not elaborate. `params` passes
parameter inputs to the three copies. The copies carry attributes that keep synthesis from merging them;
Vivado 2025.2 built one neuron for all three without them. An unknown `voter` raises `ValueError` instead of
giving the median, and the generated header no longer reads as a DO-254 or IEC 61508 claim.
