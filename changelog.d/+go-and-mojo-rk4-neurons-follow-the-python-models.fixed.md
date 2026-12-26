<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The Go and Mojo RK4 neurons follow the Python models where they left them silently. A Hodgkin-Huxley sample of one
millisecond takes `round(1 / dt)` sub-steps with a half rounded to even; both libraries rounded it up, so at `dt=0.4`
they ran three instead of two, and at `dt=2` one instead of none, which gave a potential of 20931 mV and a spike. A
state that stopped being finite or left the physical bounds of the model came back as NaN, as an impossible potential
or, after the reset, as an ordinary spike. The run now ends with a `FloatingPointError` that names the sample. Traces
within the bounds and with a whole number of sub-steps are unchanged. A library that was built before goes on as it did;
build it again.
