<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`POST /api/dcls/evaluate` refuses a centre, width or weight outside the signed 16-bit Q8.8 range with HTTP 422 and
names the place; it answered HTTP 500. A given vector of spikes or weights decides the number of taps, so the tent
profile of the answer belongs to the contraction beside it, and a stated `n_taps` that differs is refused. A vector
holds at most 256 taps.
