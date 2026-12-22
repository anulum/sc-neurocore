<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The locked-dependency audit of the Mojo environment refused CVE-2026-124249 (`http.cookiejar`) on 2026-12-10.
Grype now lists the CPython 3.14.11 and 3.15.3 backports beside 3.16.0a2 as its fixes, and the reviewed
exception required the list to name its boundary alone. An unreleased-fix exception now names the first fix
Grype lists above the installed version, which for the installed python 3.15.2 is 3.15.3, so a backport to the
installed release line can never be passed over; a fixed-code exception still needs its boundary listed alone.
The cookie record names 3.15.3 and still lapses when conda-forge publishes it, which is when the Mojo lock moves
to that release.
