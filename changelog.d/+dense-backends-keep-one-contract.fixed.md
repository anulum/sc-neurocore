<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The backends of `mixed_dense_forward_batch` refuse a number that is not a code of its format, as the Python floor
always promised. The dispatcher and the Rust, Julia, Go and Mojo wrappers cut it to its lowest bits without a word: a
Q8.8 weight of `40000` counted as `-25536`, and a Q16.16 input of `2**31` as `-2**31` without the overflow flag. They
also check the 64-bit bound of the sums, which the Go kernel exceeded with the wrong sign, and negative or zero shapes,
and they answer an empty batch with empty arrays. The Mojo source compiles with the pinned Mojo 1.0.0 again.
