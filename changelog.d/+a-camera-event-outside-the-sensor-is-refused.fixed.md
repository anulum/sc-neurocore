<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`DVSAdapter.encode_events` refuses an event whose column or row is no pixel of the sensor, with a `ValueError` that names
it. The address was taken modulo the number of pixels, so on a sensor of 128 x 128 an event at column 130 became one at
column 2 of the next row, and one at column -1 the last of the row before.
