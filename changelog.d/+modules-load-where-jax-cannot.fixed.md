<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->
The holonomic adapters and the modules that use the JAX backend can be imported where JAX is installed but cannot be
loaded, for example on a processor without AVX2. There the import failed with a `RuntimeError`, although the adapters
only need NumPy. The refusals say whether JAX is missing or does not load, and carry the error of its import as their
cause. `sc_neurocore.accel.jax_backend.require_jax` gives the same refusal to other callers. `HAS_JAX` is read from
`sc_neurocore.accel.jax_backend`; `sc_neurocore.layers.jax_dense_layer` had it by accident and has it no longer.
