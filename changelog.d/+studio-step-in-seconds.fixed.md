<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The network canvas runs in milliseconds also while a model is open whose step is in seconds, such as `JansenRitUnit`.
It took the number as it stood, so a step of 0.0005 s became 0.0005 ms, a thousand times too short; the hardware
pipeline, the files of the network and the weight of a new connection took the same number. An imported trace without
times is now drawn with the sample interval of the open experiment, also for a model that combines many small steps.
Before the first run, the frequency response of such a model stays below half its sampling rate.
