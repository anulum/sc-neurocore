<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`py_instantaneous_rate` of the Rust engine with the exponential kernel starts at the spike, as the Python function
does. The kernel was centred on the spike and turned around, so the rate rose before the spike and fell to zero at
once. `py_psth` averages each bin over the trials that last to its end and takes the width of the whole steps in a
bin: bins of 2.5 ms at steps of 1 ms are bins of 2 ms and were counted as 3 ms. An unknown kernel, a negative width or
a step of 0 raises a `ValueError`.
