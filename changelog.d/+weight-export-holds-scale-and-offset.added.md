<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The unipolar export of `to_sc_weights` holds `weight_scale` and `weight_offset`, which restore the trained weights.
Without them the sign and the size of the weights were lost, and a layer of equal weights became zero.
