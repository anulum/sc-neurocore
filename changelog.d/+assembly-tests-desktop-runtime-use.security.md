<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The assembly tests of the desktop runtime use `dill` 0.4.1 as their archive with Python data scripts. They used
`docutils` 0.20.1, which CVE-2026-144963 and CVE-2026-144966 affect. The runtime contains neither.
