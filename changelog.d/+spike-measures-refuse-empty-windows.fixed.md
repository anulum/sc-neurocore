<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`hurst_exponent` refuses a smallest window of fewer than three steps with a `ValueError`: a line fits two steps
without a remainder, so with windows from two steps a random train got an exponent near 2, and with windows from three
it has 0.5. `rescaled_range` refuses a smallest window below one step and `transfer_entropy` a lag below one bin; they
ended in a division by zero or in an error of numpy. `permutation_entropy` gives 0 for `order=1` with the Rust helper
too, which gave NaN, and `d_prime` gives NaN and not infinity for a cluster without points.
