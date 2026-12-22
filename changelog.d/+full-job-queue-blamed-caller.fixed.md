<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

A full job queue is no longer blamed on the caller. When all four job slots and the 32 places behind them are taken,
the Studio answered a valid training, analysis, scan, fit, compile or synthesis request with "Invalid input" or an
internal error. These routes now answer HTTP 503 with `job_queue_full` and the counts, as the graph and recording
routes did. The hosted-job route keeps its 409 and the two training weight routes their 422.
