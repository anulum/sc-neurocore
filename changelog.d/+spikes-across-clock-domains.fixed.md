<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

A layer of `MultiClockSNN` that updates every so many steps gets all spikes that arrived since its last update. Before,
it saw only those of the very step of the update and lost the others, and a faster layer behind it counted one spike
again at every step. Missing names or clock intervals are refused; layers without one were left out in silence.
