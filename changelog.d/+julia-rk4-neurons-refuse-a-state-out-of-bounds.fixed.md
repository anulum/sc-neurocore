<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The Julia RK4 neurons end a run with a `FloatingPointError` that names the sample when the state stops being finite or,
for Hodgkin-Huxley, leaves the physical bounds of the Python model, as the Go and Mojo libraries do. Before, such a
state came back as NaN, as an impossible potential or, after the reset, as an ordinary spike, and a step too small to
count its sub-steps ended with an error type of Julia. Traces within the bounds are unchanged.
