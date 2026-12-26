<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The backends of `dcls_max_forward_batch` refuse the same batches with the same words. A half-width of zero was a
`ValueError` of the Python floor, a status number of the Go and Mojo libraries and an exception of Julia itself. A
weight, a centre or a half-width with a fraction, such as a weight of `0.9` that was never scaled to Q8.8, lost it
without a word and is refused now. A tap count given as a narrow NumPy integer no longer overflows. The Mojo source
compiles with the pinned Mojo 1.0.0 again.
