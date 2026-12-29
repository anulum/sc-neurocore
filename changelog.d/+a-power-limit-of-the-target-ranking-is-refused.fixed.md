<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`recommend_target` refuses `max_power_mw` with an error. The hardware profiles state no power, and the limit was
ignored without a word. A profile that states no clock frequency still passes `min_freq_mhz`; the description says so.
