<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The number of steps that the Studio shows for a model is the number that the service makes. It was fifty to a
thousand times too large for a model whose step is in seconds or combines many small ones: 10,000 instead of 100 in
100 ms of `HodgkinHuxleyNeuron`. It could also be one too small, and it stood at 100,000 for a longer run, which the
service refuses; such a run is now named with the limit. The balanced network no longer loses a step to rounding when
the step of the model is in seconds.
