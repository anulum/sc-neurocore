<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The Studio audit log keeps one unbroken chain when several requests are answered at once. Two events could name the same
predecessor, and every later row then counted as a break of the chain; with a rotating log a request could also be refused
because its log had just been moved. An event behind a row that cannot be read is refused, where an unhandled error was
raised, and the status and the log of the server name the reason. A log that already holds such a break stays reported as
broken: the guide says how to set it aside and to begin a new one.
