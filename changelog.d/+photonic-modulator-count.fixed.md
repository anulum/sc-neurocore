<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2027 Miroslav Šotek. All rights reserved.
© Code 2020–2027 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`PhotonicCompiler.compile_bitstream` reports one modulator for each bit, as its netlist has them and as `to_gdsii`
draws them. It counted the changes of phase, so a target with rings always reported one.
