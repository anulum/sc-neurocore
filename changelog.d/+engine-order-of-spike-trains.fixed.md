<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

In the Rust engine `py_spike_directionality` and `py_spike_train_order` count the coincident spikes only, as Kreuz et
al. (2017) and the Python functions do. They compared each spike with the nearest one of the other train at any
distance, so two trains without a common event could give 1, and a spike before all of the other train did not count:
a lead of 10 ms gave 0. A recording without a length and spike times that are not finite raise `ValueError`.
