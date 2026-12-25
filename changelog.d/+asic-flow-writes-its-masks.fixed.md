<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`gdsii_export.sh` of the ASIC flow writes the masks of the routed design with KLayout, for SKY130 and GF180MCU. The
former script needed a file of OpenLane that the package does not hold, and its second way failed without an error. A
layer that the process gives no number, and a cell without a drawing, now end the step with an error, and so does a
process without these files. `PhysicalRules` has the new fields `cell_masks` and `layer_map`. A third one,
`closed_gaps`, names the layers on which a narrow gap between two cells is filled: some neighbours of the SKY130 library
leave less room in the nitride cut than the rules of the process allow.
