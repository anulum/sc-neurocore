<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The Poisson, McCulloch-Pitts, integer quadratic, quadratic, theta, COBA LIF, DPI, Lapicque and perfect integrator
models run on in Python where `juliacall` is installed, its Julia does not start and no other backend is there.
`simulate(backend="auto")` ended there with the error of `juliacall`. A function of `sc_neurocore.accel.poisson`,
`mcculloch_pitts`, `iqif`, `quadratic_if`, `theta`, `coba_lif`, `dpi_neuron`, `lapicque` or `perfect_integrator` whose
library or Julia module is absent says why, and names the command that builds the library; it used to say only that it
is unavailable, and the functions of the last two ended with an `AssertionError` without a text. These functions load
their kernel themselves; `ensure_go_loaded()` and its relatives had to be called before them.

Some of these functions, called directly, answered for other arguments than the given ones:

`poisson.simulate_go` kept the low 16 bits of a generator state above 65535 and took zero for the default seed.
`mcculloch_pitts.evaluate_go` and `evaluate_mojo` read a column with a stride as if its values lay side by side, read
past the end of a flag column that is shorter than the counts, evaluated only the first value of a table with one row,
and kept the low 64 bits of a wider threshold. `iqif.simulate_go` and `simulate_mojo` kept the low 64 bits of a wider
integer. They compute with the values of the column now and refuse the rest, like the other backends. The models check
their arguments before they call these functions, so their results stay the same.
