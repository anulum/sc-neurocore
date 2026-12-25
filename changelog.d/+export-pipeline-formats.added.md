<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`ExportPipeline.run` accepts `formats`, so that a run for `["verilog"]` alone can succeed, and `ExportPipeline`
accepts `bit_width` and `frac_bits`. `sc_neurocore.export.neuron_layer.neuron_layer` puts any number of copies of
a compiled neuron side by side, up to ports of 65536 bits.
