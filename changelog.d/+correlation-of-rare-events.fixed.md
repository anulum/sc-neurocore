<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The stochastic cross-correlation of two bitstreams is computed in whole numbers from their counted ones. Before, a
difference of shares below a fixed limit counted as zero, so two long streams with rare events at different places had
a correlation of 0 where it is -1: with one event each from about 3,200 bits in the embedded port (`edge.scc` and the
crate `tinysc_riscv`), and from one million bits in `debug.sc_scope`, `stochastic_doctor`, `fusion`, `control` and the
core engine. `estimate_scc` follows the same rule and can change in its last digit.
`BitstreamDecorrelator.measure_scc` and `ActivityMonitor.observe` refuse values other than 0 and 1 and empty streams
with a `ValueError` where they are to be compared; they gave a number without meaning.

Compute again: a correlation of 0 that `edge.scc` or `tinysc_riscv` gave for more than about 3,000 bits, or one of the
others for nearly a million bits and more, where one of the streams has few ones or few zeros. Other values of
`tinysc_riscv`, which counts in 32-bit numbers, can change by up to 0.03 for a million bits, and those of the other
functions by up to 0.0002 for ten million.
