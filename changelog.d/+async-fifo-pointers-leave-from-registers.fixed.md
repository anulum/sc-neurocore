<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`sc_gray_counter` in `hdl/sc_cdc_primitives.v` keeps its Gray code in registers. Gates formed the code from the binary
counter before, so a bit could glitch while the counter stepped, and the other clock of `sc_async_fifo` could sample a
pointer that the FIFO never had. A word could be lost, or one read that was not yet written. This concerns designs
that use the FIFO between two clocks, among them every bridge that `ChipletGenerator` writes; they should be built
again. Ports and cycles stay the same. In such a bridge, Vivado's `report_cdc` listed six critical crossings (CDC-10)
and lists none now.
