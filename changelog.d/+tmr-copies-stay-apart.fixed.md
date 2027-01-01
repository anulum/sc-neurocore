<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2027 Miroslav Šotek. All rights reserved.
© Code 2020–2027 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->
The wrapper of `sc_neurocore.hdl_gen.generate_tmr_wrapper` keeps its three copies through synthesis. Without attributes
Yosys merged the registers that follow the inputs, and one copy was left for all three, without a voter.
