<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The JAX training tutorial runs from its first example to its last and states what each one prints. Its training loop
did not learn: the loss stayed at 0.333 for all 100 epochs, and it falls to 0.003 now. The export of the trained weights
called methods that `SCDenseLayer` does not have, and lost the sign of the weights; it uses `VectorizedSCLayer` now and
compares the result with the exact product.
