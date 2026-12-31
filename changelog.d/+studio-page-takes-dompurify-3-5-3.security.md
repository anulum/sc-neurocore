<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->
The code editor of the Studio page uses DOMPurify 3.5.3 to clean the texts that it shows as HTML. Monaco compiles a copy of
its own into its built files, which the override in `package.json` never reached: the page of 4.3.0 held 3.4.15, although
its release notes said 3.5.0. The build now exchanges that copy for the locked release and stops when it does not find
exactly one. Three advisories of 31 December name 3.5.0 and two of them Monaco's copy: quadratic time for an element with
many children, and a wider list of admitted tags after a change of the object prototype. The Studio gives the editor no
text of others as HTML, so neither could be reached through it.
