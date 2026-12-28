<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The wheel and Mojo instruction set checks now read one line at a time from
`objdump`. Large native libraries no longer require a full copy of the
disassembly in memory. If `objdump` fails partway through a library, both
checks warn and discard all findings for that library.
