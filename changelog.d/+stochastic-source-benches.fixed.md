<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The hand-written Icarus benches for the decorrelator and the base-two Halton
source now stop on the first wrong output. They check each rotation and a full
16-bit sequence, including pauses, wrap and reset. Pass `+vcd` to `vvp` to
record a waveform.
