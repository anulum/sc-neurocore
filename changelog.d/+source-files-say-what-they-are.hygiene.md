<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

217 source and configuration files say in their header what they are. Until now their title was the same placeholder.
`tools/spdx_header_audit.py` refuses the placeholder in every file that no record holds by its digest and that needs no
documentation first, and `--add PATH TITLE` takes the place of `--fix`, which wrote it.
