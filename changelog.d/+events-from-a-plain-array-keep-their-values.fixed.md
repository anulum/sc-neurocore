<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`DVSLoader.from_numpy` refuses a value that the integer field of an event cannot hold exactly with `ValueError`, and
names the column. NaN became the smallest time, a time in seconds became 0, and a polarity of 255 turned an ON event
into an OFF event.
