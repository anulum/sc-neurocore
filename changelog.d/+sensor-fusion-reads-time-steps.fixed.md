<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`MultiModalFusion.fuse` puts every spike at the time that its recording gives it. The time step of a sensor was not
read: the rows of each recording were spread over the whole duration, so a recording shorter than the others was
stretched and a longer one squeezed. A short recording is now followed by silence and a long one is cut. A matrix
without the channels of its sensor is refused, as is a time step that is not positive. `sc_neurocore.fusion` exports
`ModalityConfig`. Tutorial 49 is written again and runs.
