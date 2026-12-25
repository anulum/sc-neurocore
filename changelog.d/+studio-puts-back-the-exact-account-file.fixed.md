<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

A change of a Studio account that could not be recorded in the audit log is undone, and the account file now gets back
exactly the bytes it had. A file with CRLF or mixed line ends was put back with LF alone. Its accounts, roles and
permissions were restored correctly before as well.
