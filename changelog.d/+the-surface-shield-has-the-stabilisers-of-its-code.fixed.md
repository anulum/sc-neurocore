<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`SurfaceCodeShield` has the stabilisers of the rotated surface code. Two of the eight at distance 3 lay at the wrong
edge, so three pairs of stabilisers could not have been measured together. `decode` takes the majority of the data bits
at every distance; at distance 3 it had first flipped a bit that its tables named, and decoded 29 of the 126 patterns
with four wrong bits to the wrong value. `get_error_rate` returns the estimated probability of a flip and no longer the
mean of the syndromes, which is about three times as high when flips are rare.
