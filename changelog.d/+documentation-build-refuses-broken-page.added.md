<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The documentation build refuses a broken page. After MkDocs builds the site, lychee 0.24.2 checks every
internal link and anchor offline, and `tools/docs_accessibility_scan.mjs` scans every page in headless
Chromium with axe-core against WCAG 2.0 and 2.1 levels A and AA, below the deployment path of `site_url`.
The site's stylesheet `docs/stylesheets/accessibility.css` brings the header and code-token colours to the
4.5:1 text contrast and underlines links in running text, and `docs/javascripts/accessibility.js` makes
wide tables keyboard-scrollable. 25 broken in-page anchors on four pages are corrected.
