<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->
`jax_forward_pass` returns a neuron to `v_rest` and sets it to `v_reset` after a spike, as its arguments say. It used
`v_reset` as a factor of the leak and `v_rest` for the first step only, so with a reset of -1 the voltage grew by a
factor of 1.8 on every step instead of leaking. The rates between the layers have the precision of the input instead of 32 bits. The spikes for the
default values, rest and reset at 0, change only where that last digit decides.
