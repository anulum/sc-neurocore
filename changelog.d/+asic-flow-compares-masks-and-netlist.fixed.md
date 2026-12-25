<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`lvs_check.sh` of the ASIC flow compares the circuit in the masks with the routed netlist, for SKY130 and GF180MCU,
with the comparison deck of the process in KLayout. The former script compared nothing. The step fails when anything
differs, and also when the design was not compared as a whole. `PhysicalRules.comparison_deck` states the deck,
`SignoffGenerator.evaluate_lvs_report` reads the result, `make pnr` writes the netlist with supplies
`<top>_final.cdl`, and the manifest names the comparison decks.
