<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2027 Miroslav Šotek. All rights reserved.
© Code 2020–2027 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`neuro_symbolic`: an agent recognises symbols. `associate(symbol, observation)` teaches an example, on
`NeuroSymbolicPredictiveAgent` and on `VerifiableInference`, and `observe` ranks the symbols by how well an
observation fits their examples. The observation only seeded a random vector before, so the scores said nothing about
it. Without examples they still show only chance.
