<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The synthesis step of the ASIC flow writes a netlist. The former `synth.tcl` stopped at its first command under the
Makefile of the bundle, and `make` could report success. The stochastic optimisations now act before the design is
mapped to gates, and the step fails when a cell has no counterpart in the library or a register without a reset relies
on a start value. It also ends without a terminal and with a long `TMPDIR`, where Yosys 0.70 waited without an end.
