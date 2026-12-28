<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The generators of `sc_neurocore.compiler` and the scripts of the ASIC flow write no name, word or path of the caller
before they have checked it. A module, state, port or parameter needs a name that hardware source can carry. A part, a
net, a cell and a path in a Makefile or a Tcl script is one plain word, in a design and in a process of your own. A path
with a blank is refused, so give it another folder; this holds for the folder of a process design kit too. Certification
evidence stays well-formed XML with every text. `generate_sby_script`, `generate_riscv_driver` and `generate_hls_cpp`
refuse an unknown mode, operating system or tool. Generate a file again when a name in it came from somebody else.
