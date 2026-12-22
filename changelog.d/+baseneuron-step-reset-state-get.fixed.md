<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`BaseNeuron.step`, `reset_state` and `get_state` raise `NotImplementedError` again when their base bodies are
called. Since 4.3.0 the bodies held only their docstrings, so an explicit base call from untyped code returned
`None` where an `int` spike or a `dict` state is declared. The methods stay abstract, a neuron that leaves one
out still cannot be built, and the three raises are approved again in the `NotImplementedError` guard audit.
Tests call each base body directly on a real neuron.
