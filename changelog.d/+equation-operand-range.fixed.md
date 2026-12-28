<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

If you generated a circuit with SC-NeuroCore 4.3.0 or earlier for a model
and format listed below, regenerate it with more bits and check its spike
timing against the Python model. The old circuit could compute a different
equation and produce extra spikes or miss spikes. For example, in Q8.8 the
AdEx capacitance 200 became −56 and the Poisson rate conversion factor
0.001 became zero.

The equation compiler now rejects these 22 combinations of bundled defaults
and signed formats. They account for 176 of 1,608 compilation cases across
Verilog, native IR, bit-true C and Rust in both function modes.

All four targets ran the examples below in both function modes. Start with
`function_lowering="v2"` for event timing. On the tested input sequences,
`v2` matched every Python event position. This check covers those inputs
and seeds only. Check the state trajectory and event times for your own
workload before deployment.

| Old format | Missing capacity | Example format | Affected model schemas |
|---|---|---|---|
| Q8.8 | More integer bits | Q9.8 | `adex`, `coba_lif`, `iqif`, `sc_four_state_glif`, `sc_resetting_mat` |
| Q8.8 | More integer bits | Q16.16 | `brunel_wang`, `izhikevich` |
| Q8.8 | More fractional bits | Q8.9 | `hindmarsh_rose`, `ibarz_tanaka_map`, `rulkov_map`, `sc_upward_crossing_rulkov_map` |
| Q8.8 | More fractional bits | Q8.11 | `compte_wm` |
| Q8.8 | More fractional bits | Q16.16 | `connor_stevens`, `fitzhugh_rinzel`, `glif`, `hodgkin_huxley`, `pernarowski`, `poisson` |
| Q8.8 | Both | Q16.16 | `escape_rate` |
| Q8.8 | Both | Q13.19 | `medvedev_map` |
| Q8.8 | Both | Q21.11 | `sc_clipped_rational_recovery_map` |
| Q16.16 | More integer bits | Q21.11 | `sc_clipped_rational_recovery_map` |

Moving from Q16.16 to Q21.11 trades five fractional bits for range.
To keep all 16 fractional bits, use Q21.16 with `v2`. The `lut-v1`
C and Rust emitters accept words up to 32 bits.

Diagnostics give the smallest signed word that passes the stored operand checks.
Intermediate results, inputs and spike timing can require additional bits.
The compile command reports an invalid equation on one line and exits with an error.

The deployment Cocotb generator also rejects input currents outside the signed format before emitting a testbench.
Discrete maps now omit unused time-step checks and retain them for escape-rate thresholds.
Python, C and RISC-V driver setters now handle ties at both ends of a signed one-bit register.
Generated RISC-V drivers offer a double-precision current hook for 26–32-bit inputs and retain the existing float hook.
