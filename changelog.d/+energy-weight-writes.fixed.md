<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2027 Miroslav Šotek. All rights reserved.
© Code 2020–2027 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`EnergyAccountant.account` takes `weight_writes`, the number of weights that learning wrote in each layer, and charges
`HardwareCostModel.memory_write_pj` for them. The cost of a write could be set and changed nothing.
