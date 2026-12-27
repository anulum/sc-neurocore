<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`spike_triggered_covariance` gives the covariance of two spikes, for which it gave the identity matrix as for a single
one, NaN for fewer, and a matrix also for a window of one step. `spike_triggered_average` gives NaN without a spike,
where it gave zeros. A stimulus that is shorter than the train is accepted, and a window without steps is refused.
