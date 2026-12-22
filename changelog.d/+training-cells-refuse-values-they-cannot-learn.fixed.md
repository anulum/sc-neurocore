<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The training cells refuse a learnt `beta` outside `[0, 1]`, a learnt `threshold` that is not positive and finite, and a
`delta_t` that is not positive and finite. A learnt threshold of -1 made every membrane NaN. `SpikingNet` refuses a
negative `n_layers`; it built a network without hidden layers.
