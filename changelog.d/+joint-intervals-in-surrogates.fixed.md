<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`surrogate_joint_isi` moves each spike within the joint histogram of the intervals before and after it, as Louis et
al. define it. It had exchanged single intervals and lost the serial correlation that it is meant to keep. New
parameters are `dither_ms` and `dt`. This concerns the source checkout.
