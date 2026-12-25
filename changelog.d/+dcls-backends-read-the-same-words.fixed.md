<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

Every backend of the DCLS-max tent kernel reads the same spike flags and weight words. A spike entry such as 256 marks
an active tap in each of them, and a weight, centre or width outside the signed 16-bit Q8.8 range is refused. The
compiled backends kept the low bits of such a number, so their result differed from the Python reference, or they
ended with an `OverflowError`.
