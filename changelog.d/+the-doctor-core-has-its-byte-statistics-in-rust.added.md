<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The crate `stochastic_doctor_core` has two more public functions, `precision_bytes` and `histogram_bytes`. They hold what
`py_precision_bytes` and `py_histogram` computed inside the Python binding, so that a Rust program can call them too. The
two Python functions give the same results as before.
