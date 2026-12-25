<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The generated C and RISC-V drivers round a value to the same word as the compiler; they used to cut it off, and
to lose digits of words wider than 24 bits. Every generated driver refuses a value that has no word of the
register's width instead of writing another number: Python raises `ValueError`, the C setters return -1.
`decode_q` of the Python driver returns a negative value for a negative register. The generators refuse words
wider than the 32 bits of a register.
