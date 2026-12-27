<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`NASVerilogEmitter` writes a SystemVerilog package with the neurons, the bitstream length, the neuron model and the
decorrelator of each layer. It wrote a module that no compiler took: `sc_lif_neuron` has no parameter `BITSTREAM_W`,
the modules for the other neuron models do not exist, and the inputs led nowhere. A name that is no identifier of
Verilog is refused.
