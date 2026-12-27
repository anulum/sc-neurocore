<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->
`JaxSCDenseLayer` applies `dt_ms` to the input and to the noise, as `StochasticLIFNeuron` does. Only the leak followed
it, so a layer with `dt_ms=0.1` got ten times the input per millisecond, and its noise was too large by the root of
ten. Nothing changes at the default step of 1 ms.
