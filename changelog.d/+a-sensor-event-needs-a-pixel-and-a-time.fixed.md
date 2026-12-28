<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`events_to_spike_trains` and `events_to_frames` refuse events whose fields are real numbers and hold a part of a pixel, or
a time or polarity that is not finite. Column 1.5 was read as column 1, and one time that was NaN left out every event
when a duration was given.
