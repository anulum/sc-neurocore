<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

An analysis job and a catalogue scan of Studio belong to the signed-in person who submitted them. That person reads
and cancels them at `/api/analysis/jobs/{job_id}` and `/api/models/scan/jobs/{job_id}`, the address on the receipt;
everybody else gets 404. Before, both jobs belonged to the service, and only an administrator could follow them.
Clients that built the address `/api/studio/jobs/{job_id}` themselves use `status_route` from the receipt;
administrators keep the old one.
