<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`SpikeLevelDP.privatize` refuses a raster that holds something else than zeros and ones. Its guarantee is one for bits.
Counts and rates were turned into 8-bit integers first, so 256 became 0 and 0.9 became 0, and a count of 2 left the
randomised response as 2 or -1.
