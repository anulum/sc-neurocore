<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The function `py_gpfa_em` of the Rust engine takes a view such as the diagonal of a matrix, as `py_gpfa_transform`
does, and refuses arrays whose sizes do not fit the stated numbers of neurons, bins and latents. It ended with a
panic of the engine.
