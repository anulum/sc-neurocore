<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — changelog fragment
-->

An analysis job is refused with its reason. `POST /api/analysis/jobs` answered an invalid payload with a code alone,
and it accepted a job for an unknown parameter, a value that the model refuses or an equation that cannot be computed,
which then ended with only “Studio job failed.”. Studio computes the first step of the runs before it admits a job
now, and the answer names the model, the field and the reason of the direct route. A job that fails later says whether
an input was refused or a run could not compute a finite result. `/api/codegen` no longer writes a script for a
catalogue model whose constructor refuses the parameters.
