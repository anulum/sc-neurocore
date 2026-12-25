<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`SignoffSummary.drc_clean`, and with it `all_pass` and the tape-out checklist, needs a passed check of the design
rules in the new field `drc`. Before, a summary without any check counted as clean, because its list of violations was
empty.
