<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The geometry of `SSGFEngine` learns from the coherence that its own cycle reached. Before, the coherence was measured
once for all changes of the latent vector, so the gradient held the regulariser alone and the geometry never followed the
oscillators. The gradient is now carried back through the cycle and is exact. Runs with a learning rate above zero give
other numbers than before; with the default settings the difference stays small.
