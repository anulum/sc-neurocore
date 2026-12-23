<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`generate_cdc_synchroniser` refuses a word without a stated `crossing`, fewer than two `stages`, and names that are
not usable in Verilog or used twice. The modules it writes have a register in the source clock, so a signal arrives
one source cycle later, and their reset ends in step with each clock.
