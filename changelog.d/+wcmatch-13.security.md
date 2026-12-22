<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The Semgrep environment that scans a release takes wcmatch 13.0.2. Versions up to 12.0.4 match a pattern with several `**` against untrusted paths in polynomial time (GHSA-5fhc-4v76-7q52). Semgrep still asks for wcmatch 8, so the reviewed override stays; the whole repository is scanned with both versions with the same result.
