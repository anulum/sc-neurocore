<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The equation compiler encodes the authored sign before quantisation, so
the minimum fixed-point word keeps its sign across the emitters. Studio
reports a validation error for a fixed denominator that rounds to zero.
Generated C and Rust take the same wrapped quotient as RTL at the
64-bit signed division boundary.
