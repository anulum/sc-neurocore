<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The Wong-Wang, Jansen–Rit and Wilson-Cowan batches raise a `FloatingPointError` on every backend when a computed state,
rate or current leaves its range. The Go and Mojo backends raised a `RuntimeError` with a number, Julia raised its own
error type, Rust a `ValueError`, and the Python batches of the first two a `ValueError` or an `OverflowError`, so that
the exception depended on the backend that an automatic selection had found. A refused argument stays a `ValueError`. A
synaptic input beyond the range of the numbers is refused as well: some of the compiled kernels went on with the rate of
an infinite input. The Python batch of Wilson-Cowan refuses that one case with a `ValueError`.
