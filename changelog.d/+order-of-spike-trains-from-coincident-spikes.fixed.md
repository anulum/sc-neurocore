<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

In the source checkout `spike_directionality` and `spike_train_order` count the coincident spikes only and divide by
the number of spikes, as Kreuz et al. (2017) do. They compared each spike with the nearest one of the other train at
any distance, so two trains without a common event could have the largest value of 1.
