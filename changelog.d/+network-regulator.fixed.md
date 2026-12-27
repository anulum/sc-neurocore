<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`NetworkRegulator` moves no threshold below `min_threshold`, 0.01 by default; in a silent population the thresholds
became negative, and the neurons fired without input. Thresholds that already lie below it, such as millivolts, are
refused with the name of the parameter to set. The learning rate falls when the standard deviation of the rates exceeds
`max_spread` times their mean. It was compared with the variance before, which for a target rate of 0.125 or more could
never be large enough.
