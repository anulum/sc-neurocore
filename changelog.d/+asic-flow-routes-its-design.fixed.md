<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The ASIC flow takes a design to a routed layout. In releases 4.0.0 to 4.3.0 the floorplan script stopped at its first
path, and the routing script started without a design. Both now work with OpenROAD for SKY130 and GF180MCU: they build
the supply grid, a clock tree of clock buffers and the wires, and they extract the wires for the timing check. The
step fails when a cell has no supply or when a routing rule stays broken. Other processes state their layers and cells
in `PDKConfig.physical_rules`. Hold checks no longer keep a tenth of the clock period in reserve but
`DesignParams.hold_uncertainty_ns`, 0.25 ns unless you change it. The preset of GF180MCU names its five metal layers.
Before routing, the resistance and capacitance of the wires come from `PhysicalRules.wires`, because the technology
LEF of SKY130 gave less than half of the capacitance that was extracted later. A design with more than one supply and
one ground net is refused; before, no cell was connected to the others.
