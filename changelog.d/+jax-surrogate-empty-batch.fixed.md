<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->
`jax_surrogate_loss` and `jax_surrogate_gradient_step` refuse an empty batch, as `jax_forward_pass` does. The loss of an
empty batch was `nan`, and the step returned the weights as if it had learnt.
