<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

In the compiled engine `py_surrogate_joint_isi` moves each spike within the joint histogram of the intervals before
and after it. It had exchanged single intervals and lost their serial correlation. New parameters are `dither_ms` and
`dt`. The point processes have all whole steps of a duration, three and not two for 0.3 s at 0.1 s. A duration, shape,
burst size, bin or shift without a meaning is refused with `ValueError`; a bin of 0 steps had never returned.
