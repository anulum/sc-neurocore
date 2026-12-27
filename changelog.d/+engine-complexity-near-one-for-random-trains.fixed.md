<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The Rust engine computes the measures of variability as the Python functions do. `py_lempel_ziv_complexity` looks for
a copy at every earlier place: a random train of 4,000 steps has 1.04 and not 12. `py_sample_entropy` counts both
lengths over the same stretches and is infinite when no match lasts. `py_fano_factor` takes the whole steps that fit
into a window: 2 for 2.5 ms and not 3. `py_permutation_entropy` needs `order * delay` steps and gives 0 for `order` 1.
Time steps, windows, orders and tolerances without a meaning end in a `ValueError`, and so does a smallest window of
fewer than three steps for `py_hurst_exponent`: a line fits two steps without a remainder.
