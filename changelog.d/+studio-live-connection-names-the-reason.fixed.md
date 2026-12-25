<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

The live connection of the Studio names the reason of a refusal. A characterisation that a model refuses ended with
only “Invalid simulation input” or “Simulation failed” on `/ws/progress`, while `POST /api/characterize` named the
field and the reason; the last frame carries the same `detail` now, and a wrong configuration names its first wrong
field. The failed points of a heatmap state the reason of the model or the equation on every route. A streamed heatmap
refuses an axis with equal bounds, which it computed point by point although the route refuses it.
