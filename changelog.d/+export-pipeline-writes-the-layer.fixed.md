<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The documented example of `sc_neurocore.export.pipeline.ExportPipeline` runs. It ended with "Neuron 'LIF' not
found", because a pipeline without a registry had no models; it has the built-in ones now, and an empty registry
of the caller stays empty. The Verilog stage ignored `n_neurons` and `module_name`; the text is now a module of
that name with that many independent neurons. The reason of a failed stage no longer appears as the text of
`verilog`, `onnx_json`, `relay_text` or `mlir_text`, which stay empty, and `summary()` shows it.
