<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`compile_to_verilog` and `sc-neurocore compile` can write a neuron with an active-high reset, an enable
and inputs for named parameters (`control_ports`, `param_ports`; `--control-ports`, `--param-ports`).
`sc_neurocore.compiler.neuron_ports` lists these ports with the encoded values of the model. The default
output is unchanged.
