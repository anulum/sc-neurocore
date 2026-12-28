<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

Block-floating weights and outputs far beyond their format keep their sign. A weight such as 1e25 in `BFP8E3` was turned
into a 64-bit integer before it was limited, and became -127 in place of 127; an output of
`CompiledBlockFloatingDense` changed its sign in the same way, although it was flagged as an overflow.
`quantize_block_floating` refuses weights that are not finite, and `CompiledBlockFloatingDense` mantissas and exponents
that are no integers or lie outside the format; it cut 1.9 down to 1.
