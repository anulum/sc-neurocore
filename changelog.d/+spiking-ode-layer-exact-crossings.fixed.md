<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`SpikingODELayer` integrates every neuron on its own and to the end of the interval. When one neuron reached the threshold,
neurons that would have reached it later in the same step were counted and reset with it, so the spikes of a neuron
depended on its neighbours: 34 spikes in 200 ms became 25 or 19. Steps were never longer than `dt_init`, and an interval
that needed more than `max_steps_per_interval` steps ended early without a word; one call over 200 ms gave no spike.
Steps now follow an error estimate (`tolerance`), crossings are located inside the step, and an interval that is not
finished raises `RuntimeError`. The default of `max_steps_per_interval` is 10,000 instead of 100. `ODELIFDynamics`
and the layer refuse values outside their range.
