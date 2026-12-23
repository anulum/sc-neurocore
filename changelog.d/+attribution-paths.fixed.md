<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`SpikeAttributor` gives each output neuron of a network with two or more layers its own scores. It took the first row of
every earlier matrix, so all output neurons had the same scores and the later weights played no part. Weights that do
not form a chain, values that are not finite and an unknown output neuron now raise `ValueError`. The explainability
tutorial is new and its code runs.
