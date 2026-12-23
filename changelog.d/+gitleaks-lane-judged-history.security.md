<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The Gitleaks lane of the security packet took a missing report for an empty one
when the program ended with status zero. Outside a Git checkout and in one
without history Gitleaks ends so, with no commit scanned. The lane now needs a
report of the same run and at least one scanned commit; otherwise the summary
has no count and says why. It records the number of scanned commits, and its
time limit follows the load of the host.
