<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The schemas `schemas/scnir/scnir.schema.json` and `schemas/mlperf_sc/mlperf_sc_result.schema.json` refuse a name or
digest with a line feed behind it in every reader. Those that use Python's regular expressions let it through.
