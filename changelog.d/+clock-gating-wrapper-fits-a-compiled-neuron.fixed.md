<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`generate_power_domain_wrapper` connects the ports that a neuron compiled with `control_ports=True` has, and
`params` passes parameter inputs on. A spike no longer stays high while the clock is stopped, and
`<state>_out` shows the word of the neuron itself: it came one clock late and started at 0.
`always_on_signals` with any name but `spike_out`, which gave an output without a driver, and
`wakeup_cycles` below 1, which gave a neuron that never woke, raise `ValueError`.
