<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The `en` input of a network that the NIR compiler builds with one module per neuron starts a step. Without it the
neurons ran on with an input of zero while the delay lines and the learned weights stood still, so a network whose
inputs arrived slower than its clock leaked away its potentials and lost spikes. Every clock without `en` now leaves
the whole network as it is, as in the folded circuit. The neuron modules of `NetworkCompilationResult.neuron_modules`
have the input `en`.
