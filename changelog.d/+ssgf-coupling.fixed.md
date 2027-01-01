<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2027 Miroslav Šotek. All rights reserved.
© Code 2020–2027 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`SSGFConfig.K_base` and `K_alpha` set the base and the decay of the coupling between the oscillators of `SSGFEngine`.
They changed nothing. `scpn.params.build_knm_matrix` takes both as `base` and `decay`; the defaults give the former
matrix.
