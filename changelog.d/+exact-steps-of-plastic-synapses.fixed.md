<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`ShortTermPlasticitySynapse` and the dopamine of `DopamineStdpSynapse` follow the exact solution of their equations, in
Python and in the engine. With a step longer than a time constant the Euler step drove the resources and the release
probability out of the range from 0 to 1 and the dopamine below zero. At a step of 1 ms the values change slightly.
`RustTripletStdpSynapse` takes the constants of the visual cortex from Pfister and Gerstner (2006), as `TripletSTDP`
does, and no longer counts two spikes of one step as a pair that potentiates.
