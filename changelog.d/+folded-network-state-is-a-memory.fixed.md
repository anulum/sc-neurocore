<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->
The folded interconnect of `compile_network_to_fpga` keeps the state of its neurons in a memory. The
circuit reset every state word at once and read it without a clock, so that a synthesis built all of
it from registers, although the design asked for block RAM. The spikes and the cycles of a tick stay
the same. `FoldedResourceMetrics` also names the source columns and the weight storage of the fan-in.
