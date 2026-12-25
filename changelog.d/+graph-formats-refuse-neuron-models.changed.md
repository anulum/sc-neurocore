<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The stages `onnx`, `tvm_relay` and `mlir` of `ExportPipeline` refuse a neuron model with a reason. They failed for
every model before, with "'IRNode' object has no attribute 'id'". These formats know a neuron only by a threshold
and a leak, so they cannot hold its equations, its reset or its parameters. A run that asks for one of them, as
the default does, is no success. The metadata of the first stage no longer hold `ir_graph`.
