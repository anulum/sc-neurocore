<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`plan_heterogeneous_dispatch` uses `time_constants`: the first backend receives the fastest variables and the last one
the slowest. The values were ignored, so reversed time constants gave the same plan. Values that are missing, name no
state variable or are not positive and finite are refused. Without time constants the plan is the same as before.
