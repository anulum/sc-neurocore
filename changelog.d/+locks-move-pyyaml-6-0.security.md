<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The locks move PyYAML to 6.0.5. Up to 6.0.4, a long base-60 integer in a YAML document costs time that grows with the
square of its length, also through the safe loader (CVE-2026-142207). `MindDescriptionLanguage.decode` reads YAML with
the PyYAML you have installed: if you decode documents from others, install PyYAML 6.0.5 or newer. Without it, the
decoder's limit of 1 MiB per document is the only bound on that time.
