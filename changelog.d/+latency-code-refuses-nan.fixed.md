<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`latency_encode` refuses NaN with `ValueError`, with `strict=False` as well. NaN passed the check of the interval and
ended in an `IndexError`. No values at all give a raster without channels in strict mode too.
