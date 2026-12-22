<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`to_sc_weights` refuses weights and biases that are NaN or infinite and names the layer. It exported NaN weights as
zeros without a word. `SCWeightNoiseModel` refuses a `sigma` that is not finite.
The exported bias is a copy: the unipolar one changed whenever the network was trained further.
