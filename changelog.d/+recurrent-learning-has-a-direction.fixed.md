<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

A projection from a population to itself learns which neuron fires first. `plasticity="stdp"` averaged the weights of
the two directions after every step, so a chain or a sequence within one population could never be learnt. The
averaging is now an option, `Projection(..., symmetric=True)`; use it for models that need the same weight in both
directions.
