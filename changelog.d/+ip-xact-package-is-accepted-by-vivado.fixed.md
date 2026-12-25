<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`generate_ip_xact` writes a package that Vivado accepts. Vivado 2025.2 left the former `component.xml` for
`bus="axi_lite"` out of its catalogue, because it broke the schema. With a bus the component now describes the
wrapper of `generate_bus_wrapper` as its top module, with every AXI signal, the active-low reset and the register
map; before, it listed the ports of the bare neuron. Without a bus it lists the parameter inputs and the state
outputs as well, for which `state_vars` names the states. New arguments are `state_vars`, `addr_width`,
`bus_data_width` and `families`, the device families for which Vivado offers the block. The entries of `params`
no longer appear as user parameters with the value 0: they are inputs or registers of the circuit. An unknown
bus raises `ValueError`.
