<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`EscapeRateNeuron`, `SigmoidRateNeuron` and `ThresholdLinearRateNeuron` go on with their next backend when `juliacall`
is installed and its Julia does not start, or does not take the source of the unit. A `simulate` call with the automatic
choice ended with the exception of `juliacall` before when it came as far as Julia. `backend="julia"` says in both cases
that the backend is unavailable.
