<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`generate_pipeline_wrapper` connects the ports that a neuron compiled with `control_ports=True` has, puts out
every state that `equations` names, not only `v`, and passes parameter inputs on with `params`. The neuron
steps once per clock with `en` and `valid_in` high; it stepped in clocks without a sample too, and a spike was
lost when `en` fell behind it. `latency` and `valid_out` give the true delay, `stages + 2` clocks instead of
`stages`. The text no longer says that the stages reach the clock of the target: the path from the states back
to themselves stays inside one clock. A negative number of stages raises `ValueError`.
