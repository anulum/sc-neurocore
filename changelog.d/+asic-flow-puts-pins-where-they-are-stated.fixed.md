<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`IOConstraintGenerator` writes a script that OpenROAD accepts, and the floorplan step runs it when it is saved as
`pins.tcl`. Every pin gets the track nearest to its offset on the stated side and layer. The step ends with an error
before it places a pin when a port, a layer or a track does not fit, and after it when a pin did not get its place. The
former script used an option that OpenROAD refuses. `auto_assign` takes the layers of the process, shares the sides of
the die evenly when it gets the design, and no longer calls every signal an input.
