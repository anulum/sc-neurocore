<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The NIR compiler builds networks with a `Delay` between an input and its first weights. It refused them, because only
populations had a register chain. The direct and the folded circuit now keep the inputs of the steps before for the
connections that read them later; before the first step an input counts as zero, as in the simulation.
