<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The Studio's co-simulation compares whole steps of a model whose step takes several clock cycles. It read the RTL on
every clock cycle before, so `COBALIFNeuron`, with four inner steps, was reported as not bit-exact although its RTL and
the bit-true C kernel agree, and the hardware path stopped at the comparison. `studio.cosim-parity.v1` names the clock
cycles of a step in `cycles_per_step` and counts model steps, and the numeric contract no longer states one clock cycle
for such a model.
