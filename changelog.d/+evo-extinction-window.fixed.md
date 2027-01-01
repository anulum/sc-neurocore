<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2027 Miroslav Šotek. All rights reserved.
© Code 2020–2027 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`evo_substrate`: after an extinction the detector begins a new window, in Python and in the runners in Rust, Go, Julia
and Mojo. The values from before the extinction stayed in the window, so a stagnated population lost `kill_fraction`
of its members in every following generation and could not recover.
