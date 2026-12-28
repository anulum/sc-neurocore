<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`HybridQuantumClassicalPipeline` stored its `noise_model` and never used it, so a circuit with noise gave the value
without noise. The model's errors of rotations, CNOT gates and readout now enter the value, the gradient and the
training. An object that is no `HeronR2NoiseModel` is refused.
