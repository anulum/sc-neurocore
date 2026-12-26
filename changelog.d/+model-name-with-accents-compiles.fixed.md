<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The bundled Wang-Buzsáki model compiles to Verilog without a stated module name: `UniversalNeuron.to_verilog` writes
Latin letters in their plain form, so the module is `sc_wang_buzsaki`. Before, the name was refused as no hardware
name. A name with other letters asks for a `module_name`.
