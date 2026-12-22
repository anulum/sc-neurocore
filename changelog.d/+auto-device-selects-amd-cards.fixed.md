<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`auto_device` selects a card with a ROCm build of PyTorch. It compared CUDA compute capabilities only, so an AMD card
was never chosen. A card without kernels in the build is still passed over without a warning. `build_has_kernels` in
`sc_neurocore.training.loops` tells whether a build serves an architecture.
