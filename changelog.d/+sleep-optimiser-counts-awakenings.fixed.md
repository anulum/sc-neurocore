<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

`SleepOptimizer` counts one re-induction sequence for each unwanted awakening. It counted every check of an
awakening before, so that a single one of four checks used up the three sequences of a night, and the later
awakenings got none. The figure `reinductions` in the sleep report changes accordingly.
