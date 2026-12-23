<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The documentation of each release from now on stays readable under `/releases/X.Y.Z/` of the site, with a menu of all
versions; `/releases/` leads to the newest one. One job builds it from the release tag with mike and cannot write. A
second job, which installs nothing, checks that the step adds one release and changes no earlier one, and writes it to
the branch `gh-pages`. The site itself keeps showing the documentation of `main`.
