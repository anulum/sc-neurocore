<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`correlation_matrix` and the two correlation penalties refuse a NaN or an infinity in `eps` and `weight`.
`spike_rate_loss`, `spike_l1_loss` and `spike_l2_loss` refuse a window without a step, `spike_rate_loss` also a
`target_rate` outside `[0, 1]`.
