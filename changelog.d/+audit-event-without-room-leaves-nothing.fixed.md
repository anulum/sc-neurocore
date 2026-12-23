<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

A Studio audit event that does not fit on the disk leaves no part of its row in the log. The part stayed, and every
later event was refused, also after the disk had room again. When the log is full, the new one is now written before the
old one is set aside, so a refused event moves no log and the hash chain goes on with the next one. A log that somebody
took away still breaks the chain.
