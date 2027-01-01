<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2027 Miroslav Šotek. All rights reserved.
© Code 2020–2027 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`CrosstalkAnalyzer` of `photonic_noc` weighs each neighbouring channel with its power. `osnr_db` added the absolute
power of the channel to a relative crosstalk, so raising the laser power of all channels seemed to improve the ratio,
and a strong neighbour disturbed a weak channel no more than a weak one.
