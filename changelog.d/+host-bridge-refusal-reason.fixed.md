<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

A host that embeds Studio learns why a simulation or an analysis was refused. `POST /api/studio/host-jobs`
answered every refused model input with `invalid_hosted_job_request`; the answer now names the model, the field
and the reason, as the ordinary job route does. A request that is no valid envelope keeps the former code.
