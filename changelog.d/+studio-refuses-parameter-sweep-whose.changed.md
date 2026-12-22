<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

Studio refuses a parameter sweep whose bounds are equal. A bifurcation request with `sweep_min` equal to
`sweep_max`, or a heatmap request with equal `x` or `y` bounds, would run every point on one parameter value and
draw the repetition as a curve or a grid; the synchronous routes now answer 422 naming the axis, and job
submission answers 422 `invalid_analysis_payload` without recording a job. Bounds in descending order still
describe a span and run as before.
