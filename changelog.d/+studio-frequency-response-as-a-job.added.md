<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

A frequency response runs as a job of the Studio. `POST /api/freq-response` refused a run above the synchronous limit
with the advice to submit it to `POST /api/analysis/jobs`, which knew no such analysis; `frequency_response` is one of
its analyses now, with the request and the result of the direct route and up to 2 000 000 steps per frequency.
