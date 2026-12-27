<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`run_sc_compte_wm_network` takes NumPy numbers for the duration, the statistics window and the values of a stimulus on
the Go, Rust and Julia runtimes. They were written as `np.float64(0.02)` into the command of the runner, which refused
them. `SCCompteWMNetworkSpec` accepts a NumPy integer as seed, which only the Python network refused, and refuses `1.5`
and `True`, which it had accepted: Mojo then ran with the seed 1 for `True`, and ended in a `ctypes.ArgumentError` for
`1.5`. A runner that answers with JSON other than an object is reported as an invalid receipt and no longer as an
`AttributeError`.
