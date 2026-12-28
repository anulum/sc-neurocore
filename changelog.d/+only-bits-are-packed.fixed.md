<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`pack_bitstream` and `gpu_pack_bitstream` refuse an array that holds something else than zeros and ones. The values were
turned into bytes first and then added up: 256 and 0.9 were packed as 0, and a 2 was carried into the next bit.
