<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

Studio reads a workspace's review comments one LF-terminated record at a time. A stored comment whose text holds a
Unicode line or paragraph separator, a form feed or a similar character was split in the middle of its record,
and the whole review history of that workspace was then refused as unreadable. Records are also written with
LF endings on every platform.
