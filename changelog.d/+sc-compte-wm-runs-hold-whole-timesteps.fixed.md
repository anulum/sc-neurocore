<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

A run of the working-memory network `SC-COMPTE-WM-NETWORK` and its statistics window hold a positive whole number of
timesteps in Python, Mojo, Go, Julia and Rust. A window far below one timestep ended in a `ZeroDivisionError` in
Python and Mojo and in a panic of the Go runner, a duration far below one timestep gave a receipt of zero steps, and
`1e308` ms ended in an `OverflowError` in Python. A run of `1e300` ms, more timesteps than a 64-bit counter holds, was
started and could never end. Each is refused with the text that a broken number of timesteps already had. Some spans
of whole timesteps from 13981.96 ms on were refused because the division by 0.02 ms was rounded; they are accepted.
The check is the public function `sc_compte_wm_run_steps`, which Python and Mojo share.
