<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

A Studio audit event reads only the last row of the log. It used to read the whole log to find the hash of the row before
it, 118 ms behind 100,000 rows, and rotation is off by default. A last row without its newline no longer shares its line
with the next event, which made both unreadable.
