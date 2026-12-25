<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->


`sc_dense_folded_q88_core` reports a value that leaves its accumulator. It computed the sums in the width of the
accumulator itself, so a larger value was cut off before the comparison: `overflow` stayed low and the spike followed
the cut value. With the default 48-bit accumulator this needs more than 1,024 inputs; a narrower accumulator reached it
with a few. The sums now have the width that every input needs, and the value is limited to the accumulator afterwards.
