<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2027 Miroslav Šotek. All rights reserved.
© Code 2020–2027 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — CCW layer controls
-->

The CCW bridge now reads the short layer names that
`get_global_metrics` returns. Previously it kept the default controls
unless the caller renamed the metrics. Both forms now share one moving
mean per layer.
