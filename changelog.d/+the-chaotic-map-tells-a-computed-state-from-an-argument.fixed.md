<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

When a step of the two-state chaotic map left the range of floating-point numbers, the Rust and the Julia backend raised
a `ValueError`, as for a wrong argument, while Python, Go and Mojo raised a `FloatingPointError`. All five raise the
`FloatingPointError` now, and so does `step` of the map in the engine.
