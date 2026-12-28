<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

Studio's replay pack tests no longer shrink `MAX_PACK_BYTES` or replace `run_experiment`: a really oversized pack
and a real file one byte over the 32 MiB limit are refused, and a fresh process shows that a refused replay never
loads the model simulator that an experiment run loads.
