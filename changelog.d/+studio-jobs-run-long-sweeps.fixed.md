<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

A job runs every sweep that the direct route sends to it. A curve, sweep, heatmap or sensitivity of more than 100,000
steps for each run was refused with the advice to submit it as a job, but the job had the same limit and ended with
only “Studio job failed.”; it may take 2,000,000 steps for each run now, like a simulation job. A longer run is
refused without the advice to submit it as a job. `recommended_route` is `POST /api/analysis/jobs` for every analysis;
it named the simulation also where a sweep was asked for. A heatmap over the time step of a model, `dt_ms` of
`PoissonNeuron`, no longer cuts a run that needs more steps than the first one: it is refused with its number of
steps, as every other run is.
