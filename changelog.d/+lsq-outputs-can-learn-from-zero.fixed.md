<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

An output of `LSQLinear` whose weights are all zero, or whose step size falls to zero or below, can learn; it stayed
silent for good before. `export_quantized()` of a layer that has not run yet sets the step from its weights and no
longer returns codes of zero. The exports refuse weights, steps, inputs and bounds that are not finite, which they
turned into integers, and `LSQQuantizer` refuses another number of channels than its own. The exported bias is a copy
and no longer changes when the layer trains on.
