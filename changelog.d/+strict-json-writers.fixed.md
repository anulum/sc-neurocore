<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

Reports, exports, digests and Studio records are written as strict JSON: a value that is infinite or not a number is
refused with `ValueError` instead of being written as `Infinity` or `NaN`, which strict readers refuse. An export that is
refused leaves an older file as it was. Twenty files whose digests are held by records follow later.
