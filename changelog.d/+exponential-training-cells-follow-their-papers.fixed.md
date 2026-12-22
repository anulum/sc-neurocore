<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`ExpIFCell` and `AdExCell` follow the equations of the papers they cite. The exponential term lacked its share
`1 - beta` of a step, and a spike subtracted the threshold instead of returning the membrane to rest. Both cells fired
without any input, and after one strong input they fired without end. The membrane of `AdExCell` now decays to `v_rest`;
it decayed to 0. Networks trained with these cells need new training.
