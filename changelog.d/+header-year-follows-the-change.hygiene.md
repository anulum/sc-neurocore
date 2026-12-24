<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The generators of this repository write the end year of an ownership header when the content of a file changes, not when
the calendar does, so the checks of generated files stay green on the first of January. A JSON sidecar may end in any year
from 2026 to the present one. The generators of JSON records date it, and `python -m tools.json_sidecar FILE` does so after
an edit by hand.
