<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The Semgrep lane of the security packet counted a missing or unreadable report
as a scan without findings, and only the exit status decided. It now passes
only on a report that the same run wrote, that names no error of the scan and
covers files; otherwise the summary has no count and says why. The time limit
follows the load of the host.
