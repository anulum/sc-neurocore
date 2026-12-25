<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

A one-parameter sweep of a model without a scalar state is refused with a reason. `POST /api/bifurcation` answered
HTTP 500 for `AmariNeuralField`, `ContinuousAttractorNeuron`, `HybridFisherPosnerLIFNeuron`, `LeakyCompeteFireNeuron`,
`McCullochPittsNeuron` and `RallCableNeuron`, whose runs record arrays or no state at all; it is HTTP 422 now. An
unknown `variable` is answered with the names that the run records instead of `Invalid input`.
