<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The Rust engine computes the information measures as the Python functions do. `py_noise_entropy` compares the words
that the repeats of a stimulus have at the same time: ten equal repeats give 0 and not more than 3 bits.
`py_stimulus_specific_information` returns an array with the bits of each stimulus instead of one number for all.
`py_kozachenko_leonenko_mi` adds noise of 1e-10 of the range, so that values that repeat can be used, and gives NaN
for too few samples. Parameters without a meaning, such as bins without steps, end in a `ValueError`; they ended the
call with a panic.
