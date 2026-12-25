<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`drc_check.py` of the ASIC flow checks the masks with the rule deck of the process, for SKY130 and GF180MCU. The
former script checked nothing. The step fails when a rule is broken, and also when the deck did not run in full.
`PhysicalRules.rule_deck` states the deck, `SignoffGenerator.evaluate_drc_report` and
`SignoffGenerator.drc_violations` read the result, and the manifest names the decks that the processes really have.
