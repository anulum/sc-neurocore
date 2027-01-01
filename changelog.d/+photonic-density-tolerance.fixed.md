<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2027 Miroslav Šotek. All rights reserved.
© Code 2020–2027 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The photonic co-design loop blocks sound bitstreams at most at the configured rate `density_alpha` for the whole
design. The tolerance was meant for one channel of independent bits: a design of 96 sound channels was nearly always
refused, and a single one 3.6 times as often as configured, because successive words of a shift register are
correlated.
