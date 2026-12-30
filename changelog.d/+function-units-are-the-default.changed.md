<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

Generated circuits compute `exp`, `sin`, `sqrt` and the other functions with the `v2` function units unless `lut-v1` is
chosen. The fixed tables of `lut-v1` were the default. Measured over the bundled models that call a function and
compile, the least exact call of each was off by 8 to 3,361 steps of the format at Q8.8 with the tables, and by at most
0.62 with the units; at Q16.16 by at least 2,045 steps, and by at most 3.3 with the units.
Over 400 steps at each of up to nine constant inputs, 16 of 32 models at Q16.16 fired a different number of times than
the floating-point model with the tables. With the units five do: `connor_stevens`, `ermentrout_kopell_map_neuron`,
`exp_if`, `hodgkin_huxley` and `medvedev_map`.
The new circuits are larger and take longer to simulate. `exp_if` at Q16.16 takes 13,063 look-up tables and 112
multipliers of a 7-series FPGA in place of 5,843 and 24, as Yosys counts them.
A unit returns large values that the end of a table cut off, so a product can leave the word where it did not before.
Among the models this concerns `exp_if` at Q32.32: compile it at Q42.22, or keep the tables.
To keep the former circuit, pass `function_lowering="lut-v1"` in Python or `--function-lowering lut-v1` on the command
line. The formal jobs of the catalogue prove the circuits with the tables, so the hardware path of the Studio calls a
model with functions `PROVEN AT OTHER PARAMETERS`. `compile_to_ir` can refuse a divisor that it accepts with the
tables, because a unit has more values that have to be shown to be nonzero.
