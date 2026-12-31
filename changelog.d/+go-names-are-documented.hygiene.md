<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

Every exported Go name, package and test now has a comment that says what it does. The count of undocumented Go names in
`tools/go_doc_ceiling.json` is zero, so the checks refuse a new exported name without one.
