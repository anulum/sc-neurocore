<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The event camera functions of `sc_neurocore.sensors.dvs` refuse an event outside the sensor. Such an event was counted
in another pixel or channel. Events after `duration_us` are left out; they were piled into the last time bin. The
documentation names the order of the channels as it is. Tutorial 45 is written again and runs.
